import logging
import re
from dataclasses import dataclass

import torch


log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeviceInfo:
    """
    Device performance information. Built-in entries contain theoretical
    datasheet values; backends may register their own estimates. When a data
    sheet reports both Tensor/Matrix-Core and non-Tensor-Core numbers, the
    higher (Tensor Core) number is used.

    NVIDIA data sheets since Hopper (H100) only publish Tensor-Core TFLOPS
    with 2:4 structured sparsity (marked ``*With sparsity``).  For devices
    whose ``tops`` include sparsity, set ``tops_sparsity_factor`` to 2 so
    that callers can recover the dense (non-sparse) throughput used by
    cuBLAS / cuDNN in normal (non-sparse) workloads.

    Bandwidth numbers are tricky, because there are platform differences
    that may not show up in the profiler trace.
    """

    tops: dict[torch.dtype | str, float]
    dram_bw_gbs: float
    dram_gb: float
    tops_sparsity_factor: int = 1


# Indexing is based on `torch.cuda.get_device_name()`, normalized to upper-case.
# TODO investigate profiler support for tf32 and allow device to report correct number when it's turned on.
_device_mapping: dict[str, DeviceInfo] = {
    # Source: NVIDIA GB300 NVL72, "Individual Blackwell Ultra GPU Specifications",
    # GB300 column. Tensor Core rows there are SPARSE; dense is 1/2. FP32/FP64 are
    # already dense. Values below are all DENSE, so no sparsity factor.
    # @lint-ignore https://www.nvidia.com/en-us/data-center/gb300-nvl72/
    "NVIDIA GB300": DeviceInfo(
        tops={
            torch.float64: 1.3,
            torch.float32: 80.0,
            "torch.tf32": 1250.0,
            torch.bfloat16: 2500.0,
            torch.float16: 2500.0,
            torch.float8_e4m3fn: 5000.0,
            torch.float8_e4m3fnuz: 5000.0,
            torch.float8_e5m2: 5000.0,
            torch.float8_e5m2fnuz: 5000.0,
            torch.float8_e8m0fnu: 5000.0,
            torch.int8: 165.0,
        },
        dram_bw_gbs=8000.0,
        dram_gb=279.0,
    ),
    # Source: NVIDIA Blackwell datasheet, "Individual Blackwell GPU Specifications",
    # HGX B200 column. Tensor Core rows there are SPARSE; dense is 1/2. FP32/FP64 are
    # already dense. Values below are all DENSE, so no sparsity factor.
    # @lint-ignore https://www.nvidia.com/en-us/data-center/hgx/
    "NVIDIA B200": DeviceInfo(
        tops={
            torch.float64: 37.0,
            torch.float32: 75.0,
            "torch.tf32": 1125.0,
            torch.bfloat16: 2250.0,
            torch.float16: 2250.0,
            torch.float8_e4m3fn: 4500.0,
            torch.float8_e4m3fnuz: 4500.0,
            torch.float8_e5m2: 4500.0,
            torch.float8_e5m2fnuz: 4500.0,
            torch.float8_e8m0fnu: 4500.0,
            torch.int8: 4500.0,
        },
        dram_bw_gbs=7700.0,
        dram_gb=180.0,
    ),
    # Source:
    # @lint-ignore https://www.nvidia.com/en-us/data-center/h100/
    # Tensor Core values are *with sparsity* per the datasheet.
    "NVIDIA H100": DeviceInfo(
        tops={
            torch.float64: 67.0,
            torch.float32: 67.0,
            "torch.tf32": 989.0,
            torch.bfloat16: 1979.0,
            torch.float16: 1979.0,
            torch.float8_e8m0fnu: 3958.0,
            torch.float8_e8m0fnu: 3958.0,
            torch.float8_e4m3fnuz: 3958.0,
            torch.float8_e5m2: 3958.0,
            torch.float8_e5m2fnuz: 3958.0,
            torch.float8_e8m0fnu: 3958.0,
            torch.int8: 3958.0,
        },
        dram_bw_gbs=3350,
        dram_gb=80,
        tops_sparsity_factor=2,
    ),
    # Source:
    # @lint-ignore https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/
    # nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf
    "NVIDIA A100": DeviceInfo(
        tops={
            torch.float64: 19.5,
            torch.float32: 19.5,
            torch.bfloat16: 312.5,
            torch.float16: 312.5,
            # Not in datasheet: float8
            torch.int8: 624.0,
            "torch.tf32": 156.0,
        },
        dram_bw_gbs=2039.0,
        dram_gb=80.0,
    ),
    # Source:
    # @lint-ignore https://resources.nvidia.com/en-us-gpu-resources/l4-tensor-datasheet
    "NVIDIA L4": DeviceInfo(
        tops={
            # This is a guess, not in datasheet
            torch.float64: 15.1,
            torch.float32: 30.3,
            "torch.tf32": 120.0,
            torch.bfloat16: 242.0,
            torch.float16: 242.0,
            torch.float8_e8m0fnu: 485.0,
            torch.float8_e8m0fnu: 485.0,
            torch.float8_e4m3fnuz: 485.0,
            torch.float8_e5m2: 485.0,
            torch.float8_e5m2fnuz: 485.0,
            torch.float8_e8m0fnu: 485.0,
            torch.int8: 485.0,
        },
        dram_bw_gbs=3350,
        dram_gb=24,
    ),
    # Source:
    # @lint-ignore https://www.amd.com/content/dam/amd/en/documents\
    # /instinct-tech-docs/product-briefs/amd-instinct-mi355x-gpu-brochure.pdf
    "AMD MI355X": DeviceInfo(
        tops={
            torch.float64: 78.6,
            torch.float32: 157.3,
            # not specified, fall back to float32 numbers
            "torch.tf32": 157.3,
            torch.bfloat16: 2516.6,
            torch.float16: 2516.6,
            torch.float8_e8m0fnu: 5033.2,
            torch.float8_e4m3fn: 5033.2,
            torch.float8_e4m3fnuz: 5033.2,
            torch.float8_e5m2: 5033.2,
            torch.float8_e5m2fnuz: 5033.2,
            torch.int8: 5033.2,
        },
        dram_bw_gbs=8000.0,
        dram_gb=288.0,
    ),
    # Source:
    # @lint-ignore https://www.amd.com/content/dam/amd/en/documents\
    # /instinct-tech-docs/product-briefs/amd-instinct-mi350x-gpu-brochure.pdf
    "AMD MI350X": DeviceInfo(
        tops={
            torch.float64: 72.1,
            torch.float32: 144.2,
            # not specified, fall back to float32 numbers
            "torch.tf32": 144.2,
            torch.bfloat16: 2309.6,
            torch.float16: 2309.6,
            torch.float8_e8m0fnu: 4614.0,
            torch.float8_e8m0fnu: 4614.0,
            torch.float8_e4m3fnuz: 4614.0,
            torch.float8_e5m2: 4614.0,
            torch.float8_e5m2fnuz: 4614.0,
            torch.float8_e8m0fnu: 4614.0,
            torch.int8: 4614.0,
        },
        dram_bw_gbs=8000.0,
        dram_gb=288.0,
    ),
    # Source:
    # @lint-ignore https://www.amd.com/content/dam/amd/en/documents\
    # /instinct-tech-docs/data-sheets/amd-instinct-mi300a-data-sheet.pdf
    "AMD MI300A": DeviceInfo(
        tops={
            torch.float64: 122.6,
            torch.float32: 122.6,
            "torch.tf32": 490.3,
            torch.bfloat16: 980.6,
            torch.float16: 980.6,
            torch.float8_e8m0fnu: 1961.2,
            torch.float8_e8m0fnu: 1961.2,
            torch.float8_e4m3fnuz: 1961.2,
            torch.float8_e5m2: 1961.2,
            torch.float8_e5m2fnuz: 1961.2,
            torch.float8_e8m0fnu: 1961.2,
            torch.int8: 1961.2,
        },
        dram_bw_gbs=5300.0,
        dram_gb=128.0,
    ),
    # Source:
    # @lint-ignore https://www.amd.com/content/dam/amd/en/documents/\
    # instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf
    "AMD MI300X": DeviceInfo(
        tops={
            torch.float64: 163.4,
            torch.float32: 163.4,
            "torch.tf32": 653.7,
            torch.bfloat16: 1307.4,
            torch.float16: 1307.4,
            torch.float8_e8m0fnu: 2614.9,
            torch.float8_e8m0fnu: 2614.9,
            torch.float8_e4m3fnuz: 2614.9,
            torch.float8_e5m2: 2614.9,
            torch.float8_e5m2fnuz: 2614.9,
            torch.float8_e8m0fnu: 2614.9,
            torch.int8: 2614.9,
        },
        dram_bw_gbs=5300.0,
        dram_gb=192.0,
    ),
    # Source:
    # @lint-ignore https://www.amd.com/content/dam/amd/\
    # en/documents/instinct-business-docs/product-briefs/instinct-mi210-brochure.pdf
    "AMD MI210X": DeviceInfo(
        tops={
            torch.float64: 45.3,
            torch.float32: 45.3,
            # not specified, fall back to float32 numbers
            "torch.tf32": 45.3,
            torch.bfloat16: 181.0,
            torch.float16: 181.0,
            # not specified, fall back to float16 numbers
            torch.float8_e8m0fnu: 181.0,
            torch.float8_e8m0fnu: 181.0,
            torch.float8_e4m3fnuz: 181.0,
            torch.float8_e5m2: 181.0,
            torch.float8_e5m2fnuz: 181.0,
            torch.float8_e8m0fnu: 181.0,
            torch.int8: 181.0,
        },
        # pcie4.0x16
        dram_bw_gbs=1600.0,
        dram_gb=64.0,
    ),
    # Source:
    # @lint-ignore https://www.amd.com/en/products/accelerators/instinct/mi200/mi250x.html
    # The datasheet numbers are for the 2-die module; ROCm exposes each die as its own device,
    # so the matrix rows below are half of the module's matrix figures (fp64/fp32 95.7, fp16/bf16
    # and int8 383). dram_bw_gbs is AMD's stated 1.6 TB/s per GCD.
    # CDNA2 has no fp8 matrix instructions, so the fp8 dtypes are left out; datasheet_tops()
    # reports a missing dtype as unknown rather than guessing.
    "AMD MI250X": DeviceInfo(
        tops={
            torch.float64: 47.85,
            torch.float32: 47.85,
            # not specified, fall back to float32 numbers
            "torch.tf32": 47.85,
            torch.bfloat16: 191.5,
            torch.float16: 191.5,
            torch.int8: 191.5,
        },
        dram_bw_gbs=1600.0,
        dram_gb=64.0,
    ),
    # Source:
    # @lint-ignore https://www.amd.com/en/products/graphics/workstations/radeon-pro/w7800-48gb.html
    "AMD RADEON PRO W7800 48GB": DeviceInfo(
        tops={
            # RDNA3 runs fp64 at 1/32 of the fp32 rate quoted here
            torch.float64: 1.41,
            torch.float32: 45.2,
            # not specified, fall back to float32 numbers
            "torch.tf32": 45.2,
            torch.bfloat16: 90.4,
            torch.float16: 90.4,
            # RDNA3 WMMA runs int8 at the fp16 rate
            torch.int8: 90.4,
        },
        dram_bw_gbs=864.0,
        dram_gb=48.0,
    ),
    # Source:
    # @lint-ignore https://www.amd.com/en/products/graphics/workstations/radeon-pro/w7900.html
    "AMD RADEON PRO W7900": DeviceInfo(
        tops={
            # RDNA3 runs fp64 at 1/32 of the fp32 rate quoted here
            torch.float64: 1.92,
            torch.float32: 61.3,
            # TF32 is not specified; fall back to the FP32 throughput.
            "torch.tf32": 61.3,
            torch.bfloat16: 123.0,
            torch.float16: 123.0,
            # RDNA3 WMMA runs int8 at the fp16 rate
            torch.int8: 123.0,
        },
        dram_bw_gbs=864.0,
        dram_gb=48.0,
    ),
    # Source:
    # @lint-ignore https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xt.html
    "AMD RADEON RX 7900 XT": DeviceInfo(
        tops={
            # RDNA3 runs fp64 at 1/32 of the fp32 rate quoted here
            torch.float64: 1.61,
            torch.float32: 51.6,
            # not specified, fall back to float32 numbers
            "torch.tf32": 51.6,
            torch.bfloat16: 103.0,
            torch.float16: 103.0,
            # RDNA3 WMMA runs int8 at the fp16 rate
            torch.int8: 103.0,
        },
        dram_bw_gbs=800.0,
        dram_gb=20.0,
    ),
    # Source:
    # @lint-ignore https://www.intel.com/content/www/us/en/products/sku/241598/
    # intel-arc-b580-graphics/specifications.html
    "INTEL B580": DeviceInfo(
        tops={
            # Estimated from published single-precision throughput.
            torch.float64: 6.83,
            torch.float32: 13.67,
            "torch.tf32": 116.5,
            torch.bfloat16: 116.5,
            torch.float16: 116.5,
            # not specified, fall back to fp16 matrix throughput
            torch.float8_e8m0fnu: 116.5,
            torch.float8_e4m3fnuz: 116.5,
            torch.float8_e5m2: 116.5,
            torch.float8_e5m2fnuz: 116.5,
            torch.int8: 233,
        },
        dram_bw_gbs=456.0,
        dram_gb=12.0,
    ),
    # Source:
    # @lint-ignore https://www.intel.com/content/www/us/en/products/sku/245797/
    # intel-arc-pro-b70-graphics/specifications.html
    "INTEL B70": DeviceInfo(
        tops={
            torch.float64: 11.47,
            torch.float32: 22.94,
            "torch.tf32": 183.5,
            torch.bfloat16: 183.5,
            torch.float16: 183.5,
            torch.float8_e8m0fnu: 183.5,
            torch.float8_e4m3fnuz: 183.5,
            torch.float8_e5m2: 183.5,
            torch.float8_e5m2fnuz: 183.5,
            torch.int8: 367,
        },
        dram_bw_gbs=608.0,
        dram_gb=32.0,
    ),
    # Source:
    # @lint-ignore https://www.intel.com/content/www/us/en/products/sku/245796/
    # intel-arc-pro-b65-graphics/specifications.html
    "INTEL B65": DeviceInfo(
        tops={
            torch.float64: 6.14,
            torch.float32: 12.28,
            "torch.tf32": 98.5,
            torch.bfloat16: 98.5,
            torch.float16: 98.5,
            torch.float8_e8m0fnu: 98.5,
            torch.float8_e4m3fnuz: 98.5,
            torch.float8_e5m2: 98.5,
            torch.float8_e5m2fnuz: 98.5,
            torch.int8: 197,
        },
        dram_bw_gbs=608.0,
        dram_gb=32.0,
    ),
    # Source:
    # @lint-ignore https://www.intel.com/content/www/us/en/products/sku/243916/
    # intel-arc-pro-b60-graphics/specifications.html
    "INTEL B60": DeviceInfo(
        tops={
            torch.float64: 6.14,
            torch.float32: 12.28,
            "torch.tf32": 98.5,
            torch.bfloat16: 98.5,
            torch.float16: 98.5,
            torch.float8_e8m0fnu: 98.5,
            torch.float8_e4m3fnuz: 98.5,
            torch.float8_e5m2: 98.5,
            torch.float8_e5m2fnuz: 98.5,
            torch.int8: 197,
        },
        dram_bw_gbs=456.0,
        dram_gb=24.0,
    ),
    # Source:
    # @lint-ignore https://www.intel.com/content/www/us/en/products/sku/242615/
    # intel-arc-pro-b50-graphics/specifications.html
    "INTEL B50": DeviceInfo(
        tops={
            torch.float64: 5.33,
            torch.float32: 10.65,
            "torch.tf32": 85.0,
            torch.bfloat16: 85.0,
            torch.float16: 85.0,
            torch.float8_e8m0fnu: 85.0,
            torch.float8_e4m3fnuz: 85.0,
            torch.float8_e5m2: 85.0,
            torch.float8_e5m2fnuz: 85.0,
            torch.int8: 170,
        },
        dram_bw_gbs=224.0,
        dram_gb=16.0,
    ),
    # Source:
    # @lint-ignore https://www.intel.com/content/www/us/en/products/sku/240957/
    # intel-arc-graphics-140v/specifications.html
    # Lunar Lake iGPU: LPDDR5X-8533 on a 128-bit bus; 8 Xe cores, 64 INT8 TOPS XMX at
    # 1.95 GHz (the lowest 140V SKU; the faster SKUs reach 2.05 GHz).
    # The memory is shared with the CPU and comes in several sizes, so dram_gb is
    # a representative value; the driver appends the size to the device name
    # (see _DEVICE_NAME_MEMORY_SUFFIX_RE).
    "INTEL 140V": DeviceInfo(
        tops={
            torch.float32: 4.0,
            # not specified, fall back to float32 numbers
            "torch.tf32": 4.0,
            torch.bfloat16: 32.0,
            torch.float16: 32.0,
            torch.int8: 64,
        },
        dram_bw_gbs=136.5,
        dram_gb=16.0,
    ),
    # Source:
    # @lint-ignore https://cdrdv2-public.intel.com/851467/
    # Intel-Core-Ultra-Series1-Series2-Series3-Comparison.pdf
    # Lunar Lake iGPU, 7 Xe cores at the 1.85 GHz max graphics frequency listed for
    # every 130V SKU; per-clock rates are the 140V ones (4096 INT8 ops/clk per Xe core).
    "INTEL 130V": DeviceInfo(
        tops={
            torch.float32: 3.3,
            # not specified, fall back to float32 numbers
            "torch.tf32": 3.3,
            torch.bfloat16: 26.5,
            torch.float16: 26.5,
            torch.int8: 53,
        },
        dram_bw_gbs=136.5,
        dram_gb=16.0,
    ),
    # Source:
    # @lint-ignore https://www.intel.com/content/www/us/en/products/sku/232876/\
    # intel-data-center-gpu-max-1100/specifications.html
    "Intel(R) Data Center GPU Max 1100": DeviceInfo(
        # XeCore count: 56,
        # vector/matrix engines per XeCore: 8
        # freq: 1.55GHz
        tops={
            # Vector engine
            torch.float64: 11.1,
            torch.float32: 22.2,
            # not specified, fall back to float32 numbers
            "torch.tf32": 22.2,
            # Matrix engine
            torch.float16: 355.5,
            torch.bfloat16: 355.5,
            # no native fp8, fp8 matmuls run at the fp16 rate
            torch.float8_e8m0fnu: 355.5,
            torch.float8_e4m3fnuz: 355.5,
            torch.float8_e5m2: 355.5,
            torch.float8_e5m2fnuz: 355.5,
            torch.int8: 711.1,
        },
        dram_bw_gbs=1228.8,
        dram_gb=48,
    ),
    # Source:
    # @lint-ignore https://www.intel.com/content/www/us/en/ark/products/series/232874/
    # intel-data-center-gpu-max-series.html
    # The card has two tiles but a process normally uses one, so bandwidth and
    # memory are per-tile (half the datasheet values). No native fp8 rate is
    # listed; fp8 matmuls run at the fp16 rate.
    "Intel(R) Data Center GPU Max 1550": DeviceInfo(
        tops={
            torch.float32: 26.2,
            "torch.tf32": 26.2,
            torch.float16: 419.43,
            torch.bfloat16: 419.43,
            torch.float8_e4m3fn: 419.43,
            torch.float8_e4m3fnuz: 419.43,
            torch.float8_e5m2: 419.43,
            torch.float8_e5m2fnuz: 419.43,
            torch.float8_e8m0fnu: 419.43,
            torch.int8: 838.86,
        },
        dram_bw_gbs=1638.4,
        dram_gb=64,
    ),
}
_device_mapping["AMD INSTINCT MI355X"] = _device_mapping["AMD MI355X"]
_device_mapping["AMD INSTINCT MI350X"] = _device_mapping["AMD MI350X"]
_device_mapping["AMD INSTINCT MI300X"] = _device_mapping["AMD MI300X"]
_device_mapping["AMD INSTINCT MI210X"] = _device_mapping["AMD MI210X"]
_device_mapping["AMD INSTINCT MI210"] = _device_mapping["AMD MI210X"]
# Both the MI250X and the MI250 report this name; the entry uses the MI250X numbers.
_device_mapping["AMD INSTINCT MI250X / MI250"] = _device_mapping["AMD MI250X"]
# Older ROCr builds report this card without the vendor prefix.
_device_mapping["RADEON RX 7900 XT"] = _device_mapping["AMD RADEON RX 7900 XT"]
_device_mapping["Intel(R) Arc(TM) B580 Graphics"] = _device_mapping["INTEL B580"]
_device_mapping["Intel(R) Arc(TM) Pro B70 Graphics"] = _device_mapping["INTEL B70"]
_device_mapping["Intel(R) Arc(TM) Pro B65 Graphics"] = _device_mapping["INTEL B65"]
_device_mapping["Intel(R) Arc(TM) Pro B60 Graphics"] = _device_mapping["INTEL B60"]
_device_mapping["Intel(R) Arc(TM) Pro B50 Graphics"] = _device_mapping["INTEL B50"]
_device_mapping["Intel(R) Arc(TM) 140V GPU"] = _device_mapping["INTEL 140V"]
_device_mapping["Intel(R) Arc(TM) 130V GPU"] = _device_mapping["INTEL 130V"]
_device_mapping["NVIDIA GB300 Max-Q"] = _device_mapping["NVIDIA GB300"]

# Enforce the upper-case-key invariant so entries cannot silently miss
# `lookup_device_info` (which upper-cases the query before lookup).
_device_mapping = {k.upper(): v for k, v in _device_mapping.items()}

# Suffixes some hosts append to the marketing name, e.g. "AMD Instinct MI350X VF" for an SR-IOV
# virtual function or "AMD Instinct MI300X HF". Both are treated as naming variants of a
# whole card, which holds for the pass-through parts pytorch CI runs on.  A VF that is a
# fractional partition of the GPU would need its own entry rather than this fallback, since it
# would otherwise be credited with the whole card's throughput.
_DEVICE_NAME_VARIANT_SUFFIXES = ("VF", "HF")

# Integrated GPUs with shared memory report the memory size in the name, e.g.
# "Intel(R) Arc(TM) 140V GPU (16GB)"
_DEVICE_NAME_MEMORY_SUFFIX_RE = re.compile(r"\s*\(\d+\s*GB\)$")


def register_device_info(name: str, info: DeviceInfo) -> None:
    """Register backend performance information before runtime estimation."""
    _device_mapping[name.upper()] = info


def lookup_device_info(name: str) -> DeviceInfo | None:
    """
    Problem: when diffing profiles between amd and nvidia, we don't have access to the device information
    of the other one. Also, since the analysis is static, we should be able to do it on another device unrelated
    to the recorded device. Therefore, _device_mapping statically contains the information for lots of devices.
    If one is missing, please run DeviceInfo.get_device_info() and add it to _device_mapping.
      name (str): name of the device to lookup. Should map onto torch.cuda.get_device_name().
      Will be upper-cased before lookup. A trailing variant suffix (such as the " VF" an SR-IOV
      virtual function reports) or a shared-memory size (such as " (16GB)") is ignored when the
      full name has no entry.
    """
    key = name.upper()
    info = _device_mapping.get(key)
    if info is None:
        base, _, suffix = key.rpartition(" ")
        if suffix in _DEVICE_NAME_VARIANT_SUFFIXES:
            info = _device_mapping.get(base)
    if info is None:
        base = _DEVICE_NAME_MEMORY_SUFFIX_RE.sub("", key)
        if base != key:
            info = _device_mapping.get(base)
    return info


def datasheet_tops(
    dtype: torch.dtype, is_tf32: bool = False, device_name: str | None = None
) -> float | None:
    """
    Get the theoretical *dense* TFLOPS of the device for a given dtype.

    If the datasheet values include 2:4 structured sparsity
    (``tops_sparsity_factor > 1``), they are divided by that factor so
    callers always receive the throughput achievable by cuBLAS/cuDNN on
    non-sparse data.

    If ``device_name`` is given, the datasheet is looked up for that named
    device instead of querying the current device. This lets callers pin a
    device spec for deterministic, hardware-independent estimates.
    """
    if device_name is not None:
        name: str | None = device_name
    elif torch.cuda.is_available():
        name = torch.cuda.get_device_name()
    elif torch.xpu.is_available():
        name = torch.xpu.get_device_name()
    else:
        log.info("No supported device available, skipping datasheet lookup")
        return None

    if name is None:
        log.info("No device found, returning None")
        return None
    device_info = lookup_device_info(name)
    if device_info is None:
        log_str = f"Device {name} not in datasheet, returning None"
        log.info(log_str)
        return None
    if dtype not in device_info.tops:
        log.info(
            "Device %s does not have a datasheet entry for %s, returning None",
            name,
            dtype,
        )
        return None

    tops = device_info.tops[
        "torch.tf32" if dtype == torch.float32 and is_tf32 else dtype
    ]
    return tops / device_info.tops_sparsity_factor


def datasheet_dram_bw_gbs(device_name: str | None = None) -> float | None:
    """
    Get the theoretical DRAM bandwidth (GB/s) of a device from the datasheet,
    or None if the device is not present.

    If ``device_name`` is given, that named device is looked up; otherwise the
    current CUDA/XPU device is queried.
    """
    if device_name is None:
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name()
        elif torch.xpu.is_available():
            device_name = torch.xpu.get_device_name()
        else:
            log.info("No supported device available, skipping datasheet lookup")
            return None

    if device_name is None:
        log.info("No device found, returning None")
        return None

    device_info = lookup_device_info(device_name)
    if device_info is None:
        log.info("Device %s not in datasheet, returning None", device_name)
        return None
    return device_info.dram_bw_gbs
