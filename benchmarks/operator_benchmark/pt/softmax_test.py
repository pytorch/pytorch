import operator_benchmark as op_bench

import torch
import torch.nn as nn


"""
Microbenchmarks for the softmax operators.
"""


# Configs for softmax ops
softmax_configs_short = op_bench.config_list(
    attr_names=["N", "C", "H", "W"],
    attrs=[
        [1, 3, 256, 256],
        [4, 3, 256, 256],
    ],
    cross_product_configs={
        "device": ["cpu", "cuda"],
    },
    tags=["short"],
)


softmax_configs_long = op_bench.cross_product_configs(
    N=[8, 16],
    C=[3],
    H=[256, 512],
    W=[256, 512],
    device=["cpu", "cuda"],
    tags=["long"],
)


softmax_ops_list = op_bench.op_list(
    attr_names=["op_name", "op_func"],
    attrs=[
        ["Softmax", nn.Softmax],
        ["Softmax2d", nn.Softmax2d],
        ["LogSoftmax", nn.LogSoftmax],
    ],
)

softmax_two_dims_ops_list = op_bench.op_list(
    attr_names=["op_name", "op_func"],
    attrs=[
        ["Softmax", nn.Softmax],
        ["LogSoftmax", nn.LogSoftmax],
    ],
)


softmax_two_dims_configs = op_bench.config_list(
    attr_names=["M", "N", "dim"],
    attrs=[
        [700, 23258, 0],
        [700, 23258, 1],
        [1024, 23258, 1],
        [128, 128, 1],
        [48, 128, 1],
        [16, 1024, 1],
        [32, 1024, 1],
        [48, 1024, 1],
        [16, 512, 1],
        [32, 512, 1],
        [48, 512, 1],
        [16, 256, 1],
        [32, 256, 1],
        [48, 256, 1],
    ],
    cross_product_configs={
        "device": ["cpu", "cuda"],
    },
    tags=["long"],
)

# Rows too wide for the persistent softmax on CUDA, at a recommendation model's
# shapes, plus a row width that is not a multiple of 16 bytes.
softmax_two_dims_configs_long_rows = op_bench.config_list(
    attr_names=["M", "N", "dim"],
    attrs=[
        [17750, 8192, 1],
        [15750, 8192, 1],
        [12500, 8192, 1],
        [7500, 8192, 1],
        [4096, 3000, 1],
        [4096, 3004, 1],
    ],
    cross_product_configs={"device": ["cuda"], "dtype": [torch.bfloat16]},
    tags=["long_rows"],
)

softmax_two_dims_configs_long_rows_fp32 = op_bench.config_list(
    attr_names=["M", "N", "dim"],
    attrs=[
        [8192, 4096, 1],
    ],
    cross_product_configs={"device": ["cuda"], "dtype": [torch.float]},
    tags=["long_rows"],
)

# 16-bit rows of up to 2048 elements, from attention-sized to embedding-sized,
# and one width that is not a multiple of 16 bytes.
softmax_two_dims_configs_short_rows = op_bench.config_list(
    attr_names=["M", "N", "dim"],
    attrs=[
        [131072, 128, 1],
        [32768, 512, 1],
        [8192, 1024, 1],
        [8192, 2048, 1],
        [8192, 2049, 1],
    ],
    cross_product_configs={"device": ["cuda"], "dtype": [torch.bfloat16, torch.half]},
    tags=["short_rows"],
)


class SoftmaxBenchmark(op_bench.TorchBenchmarkBase):
    def init(self, N, C, H, W, device, op_func):
        self.inputs = {"input": torch.rand(N, C, H, W, device=device)}
        self.op_func = op_func()

    def forward(self, input):
        return self.op_func(input)


class Softmax2DimsBenchmark(op_bench.TorchBenchmarkBase):
    def init(self, M, N, dim, device, op_func, dtype=torch.float):
        self.inputs = {"input": torch.rand(M, N, device=device, dtype=dtype)}
        self.op_func = op_func(dim=dim)

    def forward(self, input):
        return self.op_func(input)


op_bench.generate_pt_tests_from_op_list(
    softmax_ops_list, softmax_configs_short + softmax_configs_long, SoftmaxBenchmark
)


op_bench.generate_pt_tests_from_op_list(
    softmax_two_dims_ops_list,
    softmax_two_dims_configs
    + softmax_two_dims_configs_long_rows
    + softmax_two_dims_configs_long_rows_fp32
    + softmax_two_dims_configs_short_rows,
    Softmax2DimsBenchmark,
)


if __name__ == "__main__":
    op_bench.benchmark_runner.main()
