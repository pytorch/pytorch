---
myst:
  html_meta:
    description: Stable ABI operator API in PyTorch C++ — StableLibrary and boxed kernel registration.
    keywords: PyTorch, C++, stable ABI, StableLibrary, operator, boxed kernel
---

# Stable Operators

The stable API provides tensor operations that maintain binary compatibility
across PyTorch versions.

## Tensor Class

```{doxygenclass} torch::stable::Tensor
:members:
:undoc-members:
```

**Example:**

```cpp
torch::stable::Tensor tensor = torch::stable::empty({3, 4}, ...);
float* data = tensor.data_ptr<float>();
auto shape = tensor.sizes();
```

## Device Class

```{doxygenclass} torch::stable::Device
:members:
:undoc-members:
```

**Example:**

```cpp
torch::stable::Device cpu_device(torch::headeronly::DeviceType::CPU);
torch::stable::Device cuda_device(torch::headeronly::DeviceType::CUDA, 0);
```

## Tensor Creation

```{doxygenfunction} torch::stable::empty
```

```{doxygenfunction} torch::stable::empty_strided
```

```{doxygenfunction} torch::stable::empty_like
```

```{doxygenfunction} torch::stable::new_empty(const torch::stable::Tensor &self, torch::headeronly::IntHeaderOnlyArrayRef size, std::optional<torch::headeronly::ScalarType> dtype, std::optional<torch::headeronly::Layout> layout, std::optional<torch::stable::Device> device, std::optional<bool> pin_memory)
```

```{doxygenfunction} torch::stable::new_zeros(const torch::stable::Tensor &self, torch::headeronly::IntHeaderOnlyArrayRef size, std::optional<torch::headeronly::ScalarType> dtype, std::optional<torch::headeronly::Layout> layout, std::optional<torch::stable::Device> device, std::optional<bool> pin_memory)
```

```{doxygenfunction} torch::stable::full
```

```{doxygenfunction} torch::stable::from_blob(void *data, torch::headeronly::IntHeaderOnlyArrayRef sizes, torch::headeronly::IntHeaderOnlyArrayRef strides, torch::stable::Device device, torch::headeronly::ScalarType dtype, int64_t storage_offset, torch::headeronly::Layout layout)
```

```{doxygenfunction} torch::stable::from_file
```

**Example:**

```cpp
auto tensor = torch::stable::empty(
    {3, 4},
    torch::headeronly::ScalarType::Float,
    torch::headeronly::Layout::Strided,
    torch::stable::Device(torch::headeronly::DeviceType::CUDA, 0),
    false,
    torch::headeronly::MemoryFormat::Contiguous);
```

## Tensor Manipulation

```{doxygenfunction} torch::stable::clone
```

```{doxygenfunction} torch::stable::contiguous
```

```{doxygenfunction} torch::stable::reshape
```

```{doxygenfunction} torch::stable::view(const torch::stable::Tensor &self, torch::headeronly::IntHeaderOnlyArrayRef size)
```

```{doxygenfunction} torch::stable::view(const torch::stable::Tensor &self, torch::headeronly::ScalarType dtype)
```

```{doxygenfunction} torch::stable::permute
```

```{doxygenfunction} torch::stable::flip
```

```{doxygenfunction} torch::stable::flatten
```

```{doxygenfunction} torch::stable::squeeze
```

```{doxygenfunction} torch::stable::unsqueeze
```

```{doxygenfunction} torch::stable::transpose
```

```{doxygenfunction} torch::stable::select
```

```{doxygenfunction} torch::stable::index_select
```

```{doxygenfunction} torch::stable::narrow
```

```{doxygenfunction} torch::stable::slice
```

```{doxygenfunction} torch::stable::pad
```

```{doxygenfunction} torch::stable::roll
```

```{doxygenfunction} torch::stable::repeat_interleave(const torch::stable::Tensor&, int64_t, std::optional<int64_t>, std::optional<int64_t>)
```

```{doxygenfunction} torch::stable::repeat_interleave(const torch::stable::Tensor&, std::optional<int64_t>)
```

```{doxygenfunction} torch::stable::repeat_interleave(const torch::stable::Tensor&, const torch::stable::Tensor&, std::optional<int64_t>, std::optional<int64_t>)
```

```{doxygenfunction} torch::stable::expand
```

```{doxygenfunction} torch::stable::nonzero
```

## Device and Type Conversion

```{doxygenfunction} torch::stable::to(const torch::stable::Tensor &self, std::optional<torch::headeronly::ScalarType> dtype, std::optional<torch::headeronly::Layout> layout, std::optional<torch::stable::Device> device, std::optional<bool> pin_memory, bool non_blocking, bool copy, std::optional<torch::headeronly::MemoryFormat> memory_format)
```

```{doxygenfunction} torch::stable::to(const torch::stable::Tensor &self, torch::stable::Device device, bool non_blocking, bool copy)
```

```{doxygenfunction} torch::stable::is_pinned
```

## In-place Operations

```{doxygenfunction} torch::stable::fill_
```

```{doxygenfunction} torch::stable::zero_
```

```{doxygenfunction} torch::stable::copy_
```

```{doxygenfunction} torch::stable::index_fill_(const torch::stable::Tensor &self, int64_t dim, const torch::stable::Tensor &index, const torch::stable::Tensor &value)
```

```{doxygenfunction} torch::stable::index_fill_(const torch::stable::Tensor &self, int64_t dim, const torch::stable::Tensor &index, double value)
```

## Mathematical Operations

```{doxygenfunction} torch::stable::matmul
```

```{doxygenfunction} torch::stable::mm_out(torch::stable::Tensor &out, const torch::stable::Tensor &self, const torch::stable::Tensor &mat2)
```

```{doxygenfunction} torch::stable::mm_out(torch::stable::Tensor &out, const torch::stable::Tensor &self, const torch::stable::Tensor &mat2, torch::headeronly::ScalarType out_dtype)
```

```{doxygenfunction} torch::stable::bmm_out(torch::stable::Tensor &out, const torch::stable::Tensor &self, const torch::stable::Tensor &mat2)
```

```{doxygenfunction} torch::stable::bmm_out(torch::stable::Tensor &out, const torch::stable::Tensor &self, const torch::stable::Tensor &mat2, torch::headeronly::ScalarType out_dtype)
```

```{doxygenfunction} torch::stable::amax(const torch::stable::Tensor &self, int64_t dim, bool keepdim)
```

```{doxygenfunction} torch::stable::amax(const torch::stable::Tensor &self, torch::headeronly::IntHeaderOnlyArrayRef dims, bool keepdim)
```

```{doxygenfunction} torch::stable::sum
```

```{doxygenfunction} torch::stable::sum_out
```

```{doxygenfunction} torch::stable::add
```

```{doxygenfunction} torch::stable::subtract
```

```{doxygenfunction} torch::stable::bitwise_and
```

```{doxygenfunction} torch::stable::bitwise_or
```

```{doxygenfunction} torch::stable::bitwise_left_shift
```

```{doxygenfunction} torch::stable::bitwise_right_shift
```

```{doxygenfunction} torch::stable::floor_divide
```

```{doxygenfunction} torch::stable::sort(const torch::stable::Tensor &self, int64_t dim, bool descending)
```

```{doxygenfunction} torch::stable::sort(const torch::stable::Tensor &self, std::optional<bool> stable, int64_t dim, bool descending)
```

```{doxygenfunction} torch::stable::masked_select
```

```{doxygenfunction} torch::stable::all(const torch::stable::Tensor&)
```

```{doxygenfunction} torch::stable::all(const torch::stable::Tensor&, int64_t, bool)
```

```{doxygenfunction} torch::stable::all(const torch::stable::Tensor&, std::optional<torch::headeronly::IntHeaderOnlyArrayRef>, bool)
```

```{doxygenfunction} torch::stable::equal
```

```{doxygenfunction} torch::stable::median(const torch::stable::Tensor&, int64_t, bool)
```

```{doxygenfunction} torch::stable::median(const torch::stable::Tensor&)
```

## Process Groups and Collective Work

Minimum compatible version: PyTorch 2.17.

```{doxygenclass} torch::stable::c10d::ProcessGroup
:members:
:undoc-members:
```

```{doxygenclass} torch::stable::c10d::Work
:members:
:undoc-members:
```

```{doxygenenum} torch::stable::c10d::ReduceOp
```

**Example:**

Given a Python ProcessGroup pointer `py_group` and a `torch::stable::Tensor`
named `tensor`, sum the tensor in place across the group. Hold the GIL for
`from_pyobject()` and retain `work` until the operation completes.

```cpp
#include <torch/csrc/stable/c10d.h>

auto group = torch::stable::c10d::ProcessGroup::from_pyobject(py_group);
auto work = group.allreduce({tensor}, torch::stable::c10d::ReduceOp::SUM);
work.wait();
```
