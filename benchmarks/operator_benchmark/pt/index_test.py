import operator_benchmark as op_bench

import torch


"""Microbenchmarks for aten::index with one indexed dim."""

# One indexed dim, `x[idx]`, on CUDA at a recommendation model's shapes; it
# copies whole rows like a row gather.
index_configs_rows = op_bench.config_list(
    attr_names=["M", "N", "num_rows"],
    attrs=[
        [24582, 1536, 17750],
        [24582, 1536, 7500],
    ],
    cross_product_configs={"device": ["cuda"], "dtype": [torch.bfloat16]},
    tags=["row_gather"],
)


class IndexBenchmark(op_bench.TorchBenchmarkBase):
    def init(self, M, N, num_rows, device, dtype):
        self.inputs = {
            "input_one": torch.randn(M, N, device=device, dtype=dtype),
            "index": torch.randint(M, (num_rows,), device=device),
        }
        self.set_module_name("index")

    def forward(self, input_one, index):
        return input_one[index]


op_bench.generate_pt_test(index_configs_rows, IndexBenchmark)


# One indexed dim whose rows the vectorized row gather does not take: one-element
# rows, 1-D inputs and an indexed inner dim, at fleet shapes, plus a wide
# indexed inner dim.
# The (300000000, 1) tables take 2.4 GB (int64) and 1.2 GB (int32) of device
# memory, and benchmark_core builds the inputs of every config in a file before
# filtering by tag, so these configs live in this file rather than next to
# index_select.
index_configs_elements = op_bench.config_list(
    attr_names=["input_shape", "num_indices", "dim", "dtype"],
    attrs=[
        [(300000000, 1), 5362, 0, torch.long],
        [(300000000, 1), 5362, 0, torch.int32],
        [(300000000, 1), 1040, 0, torch.int32],
        [(36103000,), 7000, 0, torch.long],
        [(864000,), 57600, 0, torch.long],
        [(3456001,), 3456000, 0, torch.long],
        [(864000, 256), 150, 1, torch.int8],
        [(4096, 4096), 2048, 1, torch.bfloat16],
    ],
    cross_product_configs={"device": ["cuda"]},
    tags=["element_gather"],
)


class IndexElementsBenchmark(op_bench.TorchBenchmarkBase):
    def init(self, input_shape, num_indices, dim, dtype, device):
        index = torch.randint(input_shape[dim], (num_indices,), device=device)
        input_one = torch.randint(-100, 100, input_shape, device=device, dtype=dtype)
        self.inputs = {
            "input_one": input_one,
            "indices": [None] * dim + [index],
        }
        self.set_module_name("index")

    def forward(self, input_one, indices):
        return torch.ops.aten.index.Tensor(input_one, indices)


op_bench.generate_pt_test(index_configs_elements, IndexElementsBenchmark)


# One indexed dim with an index strided along it, `x[idx[::step]]`.
index_configs_strided = op_bench.config_list(
    attr_names=["M", "N", "num_rows", "step"],
    attrs=[
        [24582, 1536, 17750, 2],
        [24582, 8192, 7500, 2],
    ],
    cross_product_configs={"device": ["cuda"], "dtype": [torch.bfloat16]},
    tags=["strided_index"],
)


class IndexStridedBenchmark(op_bench.TorchBenchmarkBase):
    def init(self, M, N, num_rows, step, device, dtype):
        self.inputs = {
            "input_one": torch.randn(M, N, device=device, dtype=dtype),
            "index": torch.randint(M, (num_rows * step,), device=device)[::step],
        }
        self.set_module_name("index")

    def forward(self, input_one, index):
        return input_one[index]


op_bench.generate_pt_test(index_configs_strided, IndexStridedBenchmark)


if __name__ == "__main__":
    op_bench.benchmark_runner.main()
