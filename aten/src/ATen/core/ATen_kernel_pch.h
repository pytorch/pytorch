// PCH for the per-CPU_CAPABILITY kernel sources in native/cpu. It is built once
// per capability with that capability's flags and -DCPU_CAPABILITY, so headers
// here may depend on CPU_CAPABILITY, unlike ATen_pch.h. Like ATen_pch.h it must
// not depend on native_functions.yaml (no Tensor.h, Functions.h or ops headers).
#pragma push_macro("TORCH_ASSERT_NO_OPERATORS")
#define TORCH_ASSERT_NO_OPERATORS

#include <ATen/core/ATen_pch.h>

// Chosen by how many kernel sources include them (directly or not).
#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>
#include <ATen/TensorIterator.h>
#include <ATen/cpu/vec/functional.h>
#include <ATen/cpu/vec/vec.h>
#include <ATen/native/DispatchStub.h>
#include <ATen/native/Math.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/cpu/Loops.h>
#include <ATen/native/cpu/utils.h>
#include <ATen/native/cpu/zmath.h>

#pragma pop_macro("TORCH_ASSERT_NO_OPERATORS")
