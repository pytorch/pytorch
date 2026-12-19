#pragma once
#include <ATen/ceil_div.h>
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#if defined(USE_ROCM)
#include <ATen/record_function.h>
#endif
#include <c10/cuda/CUDAGuard.h>
#include <ATen/native/cuda/Loops.cuh>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <algorithm>
#include <array>
#include <atomic>
#include <vector>

namespace at::native {

namespace {

static constexpr int64_t kILP = 4;
static constexpr int64_t kChunkSize = 65536;
static constexpr int64_t kBlockSize = 512;

// TODO(crcrpar): Add `n>5` for `low prec params & their higher prec copy`
// TensorListMetadata has to fit within the CUDA kernel launch argument limit.
// While CUDA 12.1, driver version R530+ and Volta+ would work with 32KB, we
// decide to be safe and only swap for CUDA 13+ during compile time. This saves
// binary size and will guarantees 32KB kernel arg space; older versions are
// still limited to 4KB. The 32KB values leave about 250 bytes for the kernel's
// other arguments. Scalar lists are sized for 8-byte scalars at depths 1-2
// (c10::complex<double> has its own table) and for c10::complex<double> at
// depths 3-5.
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000 && !defined(USE_ROCM)

static constexpr int32_t depth_to_max_tensors[5] = {1191, 794, 595, 476, 397};
static constexpr int32_t depth_to_max_blocks[5] =
    {2240, 2240, 2240, 2240, 2240};
static constexpr int32_t depth_to_max_tensors_scalarlist[5] =
    {794, 595, 397, 340, 297};
static constexpr int32_t depth_to_max_tensors_scalarlist_of_complex_double[2] =
    {595, 476};
// Fused optimizer metadata also holds state_steps addresses. It keeps the
// previous limits: filling 32KB sped up some long fused AdamW lists and slowed
// others.
static constexpr int32_t depth_to_max_tensors_fused[5] =
    {770, 448, 336, 252, 210};
using block_index_t = uint16_t;

#else

static constexpr int32_t depth_to_max_tensors[5] = {110, 64, 48, 36, 30};
static constexpr int32_t depth_to_max_blocks[5] = {320, 320, 320, 320, 320};
static constexpr int32_t depth_to_max_tensors_scalarlist[5] =
    {96, 64, 48, 36, 30};
static constexpr int32_t depth_to_max_tensors_scalarlist_of_complex_double[2] =
    {72, 60};
static constexpr int32_t depth_to_max_tensors_fused[5] = {110, 64, 48, 36, 30};
using block_index_t = unsigned char;

#endif

template <typename T>
__device__ __forceinline__ bool is_aligned(T* p) {
  return ((uint64_t)p) % (kILP * sizeof(T)) == 0;
}

template <typename T>
__device__ __forceinline__ void load_store(
    T* dst,
    T* src,
    int64_t dst_offset,
    int64_t src_offset) {
  using LT = at::native::memory::aligned_vector<T, kILP>;
  ((LT*)dst)[dst_offset] = ((LT*)src)[src_offset];
}

template <int n>
struct TensorListMetadata {
  static constexpr int32_t max_tensors_per_launch = depth_to_max_tensors[n - 1];
  static constexpr int32_t max_blocks_per_launch = depth_to_max_blocks[n - 1];
  const void* addresses[n][max_tensors_per_launch];
  int64_t numel_for_tensor[max_tensors_per_launch];
  block_index_t block_to_tensor[max_blocks_per_launch];
  int32_t block_to_chunk[max_blocks_per_launch];
  int32_t start_tensor_this_launch;
};

template <typename scalar_vals_t, int n>
struct TensorListScalarListMetadata {
  static constexpr int32_t max_tensors_per_launch =
      depth_to_max_tensors_scalarlist[n - 1];
  static constexpr int32_t max_blocks_per_launch = depth_to_max_blocks[n - 1];
  const void* addresses[n][max_tensors_per_launch];
  int64_t numel_for_tensor[max_tensors_per_launch];
  scalar_vals_t scalar_vals[max_tensors_per_launch];
  block_index_t block_to_tensor[max_blocks_per_launch];
  int32_t block_to_chunk[max_blocks_per_launch];
};

// note(mkozuki): `n` of 1&2 violate the limit of cuda kernel argument size
// with `c10::complex<double>`
template <>
struct TensorListScalarListMetadata<c10::complex<double>, 1> {
  static constexpr int32_t max_tensors_per_launch =
      depth_to_max_tensors_scalarlist_of_complex_double[0];
  static constexpr int32_t max_blocks_per_launch = depth_to_max_blocks[0];
  const void* addresses[1][max_tensors_per_launch];
  int64_t numel_for_tensor[max_tensors_per_launch];
  c10::complex<double> scalar_vals[max_tensors_per_launch];
  block_index_t block_to_tensor[max_blocks_per_launch];
  int32_t block_to_chunk[max_blocks_per_launch];
};

template <>
struct TensorListScalarListMetadata<c10::complex<double>, 2> {
  static constexpr int32_t max_tensors_per_launch =
      depth_to_max_tensors_scalarlist_of_complex_double[1];
  static constexpr int32_t max_blocks_per_launch = depth_to_max_blocks[1];
  const void* addresses[2][max_tensors_per_launch];
  int64_t numel_for_tensor[max_tensors_per_launch];
  c10::complex<double> scalar_vals[max_tensors_per_launch];
  block_index_t block_to_tensor[max_blocks_per_launch];
  int32_t block_to_chunk[max_blocks_per_launch];
};

// NOTE(crcrpar): This is a conservative resolution to handle `state_steps`
// whose each element is `at::Tensor` of 1 element representing the number of
// `step`s called so far.
// We're aware this struct overflows the kernel arg limit at n=1 (4244 bytes),
// but our current fused optimizers only instantiate at n>=4 so it's not a
// concern (yet).
template <int n>
struct FusedOptimizerTensorListMetadata {
  static constexpr int32_t max_tensors_per_launch =
      depth_to_max_tensors_fused[n - 1];
  static constexpr int32_t max_blocks_per_launch = depth_to_max_blocks[n - 1];
  const void* addresses[n][max_tensors_per_launch];
  int64_t numel_for_tensor[max_tensors_per_launch];
  const void* state_steps_addresses[max_tensors_per_launch];
  block_index_t block_to_tensor[max_blocks_per_launch];
  int32_t block_to_chunk[max_blocks_per_launch];
  int32_t start_tensor_this_launch;
};

template <typename T, typename U, typename... ArgTypes>
C10_LAUNCH_BOUNDS_1(kBlockSize)
__global__ void multi_tensor_apply_kernel(
    bool release_next,
    T tensorListMeta,
    U callable,
    ArgTypes... args) {
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (release_next) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
#endif
  // Hand the chunk information to the user-supplied functor to process however
  // it likes.
  callable(kChunkSize, tensorListMeta, args...);
}

inline void record_foreach_mta_launch() {
#if defined(USE_ROCM)
  RECORD_FUNCTION("aten::_foreach_mta_launch", {});
#endif
}

// Blocks of multi_tensor_apply_kernel<metadata_t, T, ArgTypes...> that fit on
// one SM of the current device. Cached per device; 0 means not queried yet, and
// a race only repeats the query.
template <typename metadata_t, typename T, typename... ArgTypes>
int multi_tensor_apply_blocks_per_sm(c10::DeviceIndex device) {
  TORCH_INTERNAL_ASSERT(device >= 0 && device < C10_COMPILE_TIME_MAX_GPUS);
  static std::array<std::atomic<int>, C10_COMPILE_TIME_MAX_GPUS> cache{};
  int blocks_per_sm = cache[device].load(std::memory_order_relaxed);
  if (blocks_per_sm == 0) {
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm,
        multi_tensor_apply_kernel<metadata_t, T, ArgTypes...>,
        kBlockSize,
        0));
    cache[device].store(blocks_per_sm, std::memory_order_relaxed);
  }
  return blocks_per_sm;
}

// A block walks its kChunkSize chunk in serial passes of kBlockSize * kILP
// elements, so a list with few chunks leaves most of the GPU idle: one
// 2^20-element tensor is 16 blocks of 32 passes. For such a list, return a
// smaller piece size that gives every SM the same number of blocks: two, or up
// to the kernel's occupancy as the list grows past 16K elements per block.
// Pieces are at least two passes, since smaller ones add host time without
// GPU gain. Callers pass each piece as its own tensor entry, so functors keep
// their compile-time chunk size. Returns kChunkSize when the list already has
// that many chunks or splitting would not change its layout.
// query_blocks_per_sm(device) gives the launched kernel's occupancy; it is only
// called for lists that can split.
inline int64_t multi_tensor_piece_size(
    const std::vector<at::Tensor>& tensors,
    int64_t max_entries,
    int (*query_blocks_per_sm)(c10::DeviceIndex)) {
  constexpr int64_t kPassSize = kBlockSize * kILP;
  const c10::DeviceIndex device = c10::cuda::current_device();
  const auto* prop = at::cuda::getDeviceProperties(device);
  const int max_blocks_per_sm = prop->maxThreadsPerMultiProcessor / kBlockSize;
  int64_t target_blocks = std::min<int64_t>(
      prop->multiProcessorCount * max_blocks_per_sm, max_entries);
  int64_t numel = 0;
  int64_t max_numel = 0;
  int64_t chunks = 0;
  for (const auto& t : tensors) {
    chunks += at::ceil_div(t.numel(), kChunkSize);
    if (chunks >= target_blocks) {
      return kChunkSize;
    }
    numel += t.numel();
    max_numel = std::max(max_numel, t.numel());
  }
  // Pieces of unsplit_passes or more passes leave every tensor whole. The
  // occupancy target below never exceeds target_blocks, so a list whose
  // smallest piece already reaches unsplit_passes here cannot split.
  const int64_t unsplit_passes =
      at::ceil_div(std::min(max_numel, kChunkSize), kPassSize);
  if (unsplit_passes <= 2 ||
      at::ceil_div(numel, target_blocks * kPassSize) >= unsplit_passes) {
    return kChunkSize;
  }
  // Register-heavy functors fit fewer blocks per SM than the thread limit.
  const int blocks_per_sm =
      std::min(query_blocks_per_sm(device), max_blocks_per_sm);
  const int64_t sms = prop->multiProcessorCount;
  const int64_t wave = std::min<int64_t>(sms * blocks_per_sm, max_entries);
  const int64_t target_blocks_per_sm = std::min<int64_t>(
      blocks_per_sm, std::max<int64_t>(2, numel / (sms * 16384)));
  target_blocks = std::min<int64_t>(sms * target_blocks_per_sm, wave);
  if (chunks >= target_blocks) {
    return kChunkSize;
  }
  // Tensors smaller than a piece add entries without adding work, so allow
  // 1/8 more entries than blocks before moving to uneven, larger pieces.
  const int64_t max_entries_split =
      std::min<int64_t>(target_blocks + target_blocks / 8, wave);
  // Binary search, in passes, for the smallest piece within that limit; the
  // entry count never grows with the piece size.
  int64_t lo =
      std::max<int64_t>(2, at::ceil_div(numel, target_blocks * kPassSize));
  int64_t hi = unsplit_passes;
  while (lo < hi) {
    const int64_t mid = (lo + hi) / 2;
    int64_t entries = 0;
    for (const auto& t : tensors) {
      entries += at::ceil_div(t.numel(), mid * kPassSize);
    }
    if (entries <= max_entries_split) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return lo < unsplit_passes ? lo * kPassSize : kChunkSize;
}

// One tensor's address in each list, advanced to the start of a piece. A list
// whose tensor does not match list 0 elementwise (the 0-D tensors of
// foreach_pointwise_op_0d_tensor1) is read whole by its functor, so its
// address is not advanced.
template <int depth>
struct TensorPieceAddresses {
  const char* base[depth];
  int64_t stride[depth];

  TensorPieceAddresses(
      const std::vector<std::vector<at::Tensor>>& tensor_lists,
      size_t t,
      bool split) {
    for (int d = 0; d < depth; d++) {
      const auto& tensor = tensor_lists[d][t];
      base[d] = static_cast<const char*>(tensor.const_data_ptr());
      stride[d] = split && tensor.numel() == tensor_lists[0][t].numel()
          ? tensor.element_size()
          : 0;
    }
  }

  const void* operator()(int d, int64_t piece_start) const {
    return base[d] + piece_start * stride[d];
  }
};

// Packs the tensors that are non-empty in list 0, cut into pieces of
// piece_size elements when it is below kChunkSize, into metadata entries with
// one block per chunk, and launches the kernel whenever the entries or blocks
// fill up, then once more for the rest. set_entry(entry, tensor_index) fills
// an entry's other per-tensor fields; tensor_index counts empty tensors too,
// and set_entry runs again for entry 0 when an entry's remaining chunks carry
// over to the next launch. on_launch(continues, tensors_started) runs after
// each launch on a full metadata struct, with tensors_started counting the
// non-empty tensors begun so far; tensors_started - 1 is the index of the
// tensor that continues only when lists are not split.
template <
    int depth,
    typename metadata_t,
    typename SetEntry,
    typename OnLaunch,
    typename T,
    typename... ArgTypes>
void multi_tensor_apply_entries(
    const std::vector<std::vector<at::Tensor>>& tensor_lists,
    metadata_t& meta,
    int64_t piece_size,
    const SetEntry& set_entry,
    const OnLaunch& on_launch,
    T callable,
    ArgTypes... args) {
  const bool split = piece_size < kChunkSize;
  int loc_block_info = 0;
  int loc_tensor_info = 0;
  int tensors_started = 0;
  [[maybe_unused]] bool first_launch = true;
  bool use_pdl = false;
  const auto launch = [&](bool more) {
    record_foreach_mta_launch();
    auto stream = at::cuda::getCurrentCUDAStream();
#if !defined(USE_ROCM)
    // Keep full stream ordering before the first grid and after the last.
    if (first_launch) {
      first_launch = false;
      use_pdl = more && at::cuda::getCurrentDeviceProperties()->major >= 9;
    } else if (use_pdl) {
      cudaLaunchAttribute attr{};
      attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr.val.programmaticStreamSerializationAllowed = 1;
      cudaLaunchConfig_t config{};
      config.gridDim = dim3(loc_block_info);
      config.blockDim = dim3(kBlockSize);
      config.stream = stream;
      config.attrs = &attr;
      config.numAttrs = 1;
      C10_CUDA_CHECK(cudaLaunchKernelEx(
          &config,
          multi_tensor_apply_kernel<metadata_t, T, ArgTypes...>,
          more,
          meta,
          callable,
          args...));
      return;
    }
#endif
    multi_tensor_apply_kernel<<<loc_block_info, kBlockSize, 0, stream>>>(
        use_pdl, meta, callable, args...);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };
  for (const auto t : c10::irange(tensor_lists[0].size())) {
    const auto tensor_numel = tensor_lists[0][t].numel();
    if (tensor_numel == 0) {
      continue;
    }
    tensors_started++;
    const TensorPieceAddresses<depth> addresses(tensor_lists, t, split);
    const auto piece_numel = split ? piece_size : tensor_numel;
    for (int64_t piece_start = 0; piece_start < tensor_numel;
         piece_start += piece_numel) {
      const auto numel = std::min(piece_numel, tensor_numel - piece_start);
      meta.numel_for_tensor[loc_tensor_info] = numel;
      for (int d = 0; d < depth; d++) {
        meta.addresses[d][loc_tensor_info] = addresses(d, piece_start);
      }
      set_entry(loc_tensor_info, t);
      loc_tensor_info++;

      // An entry is not full until all its chunks have a block. The metadata
      // type's own capacities apply: the c10::complex<double> scalar-list
      // specializations hold fewer entries than their depth's table.
      const auto chunks = at::ceil_div(numel, kChunkSize);
      for (const auto chunk : c10::irange(chunks)) {
        meta.block_to_tensor[loc_block_info] = loc_tensor_info - 1;
        meta.block_to_chunk[loc_block_info] = chunk;
        loc_block_info++;
        const bool entries_full =
            loc_tensor_info == metadata_t::max_tensors_per_launch &&
            chunk == chunks - 1;
        const bool blocks_full =
            loc_block_info == metadata_t::max_blocks_per_launch;
        if (entries_full || blocks_full) {
          const bool continues = chunk != chunks - 1;
          const bool more =
              continues || piece_start + numel < tensor_numel ||
              std::any_of(
                  tensor_lists[0].begin() + t + 1,
                  tensor_lists[0].end(),
                  [](const at::Tensor& tensor) { return tensor.numel() != 0; });
          launch(more);
          loc_block_info = 0;
          if (continues) {
            meta.numel_for_tensor[0] = numel;
            for (int d = 0; d < depth; d++) {
              meta.addresses[d][0] = meta.addresses[d][loc_tensor_info - 1];
            }
            set_entry(0, t);
            loc_tensor_info = 1;
          } else {
            loc_tensor_info = 0;
          }
          on_launch(continues, tensors_started);
        }
      }
    }
  }
  if (loc_block_info != 0) {
    launch(false);
  }
}

} // namespace

// multi_tensor_apply enables horizontal fusion across lists of tensors.
// For example, whereas you once had a for-loop of a + b = c, where a, b,
// and c are individual tensors in lists as, bs, and cs, you can now with
// fewer kernel launches compute as + bs = cs.
//
// You can also imagine bs to be a scalar list vs a tensor list.
//
// All chunks must be safe to execute concurrently, including chunks from
// different list entries. CUDA may overlap consecutive kernel launches via
// programmatic dependent launch (PDL), so launch boundaries provide no
// ordering.
//
// The functions below take in tensor lists, scalars, and a callable and
// chunk up the computation to launch as few kernels as possible (see
// multi_tensor_apply_entries). In the simplest case, everything gets bundled
// into just one kernel launch, but due to blocksize constraints, we may need
// to launch multiple kernels. Each kernel launch is defined by one
// tensorListMeta construct, which we use to track and reset the necessary
// metadata for each launch.
template <int depth, typename scalar_T, typename T, typename... ArgTypes>
void multi_tensor_apply(
    std::vector<std::vector<at::Tensor>>& tensor_lists,
    at::ArrayRef<Scalar> scalars,
    T callable,
    ArgTypes... args) {
  TORCH_CHECK(
      tensor_lists.size() == depth,
      "Number of tensor lists has to match the depth.");
  const size_t n_tensors = tensor_lists[0].size();
  using scalar_vals_t = typename T::opmath_t;
  using metadata_t = TensorListScalarListMetadata<scalar_vals_t, depth>;
  metadata_t tensorListMeta;

  const int64_t piece_size = multi_tensor_piece_size(
      tensor_lists[0],
      metadata_t::max_tensors_per_launch,
      &multi_tensor_apply_blocks_per_sm<metadata_t, T, ArgTypes...>);
  size_t scalar_index = n_tensors;
  scalar_vals_t scalar{};
  multi_tensor_apply_entries<depth>(
      tensor_lists,
      tensorListMeta,
      piece_size,
      [&](int entry, size_t t) {
        if (t != scalar_index) {
          scalar = scalars[t].to<scalar_T>();
          scalar_index = t;
        }
        tensorListMeta.scalar_vals[entry] = scalar;
      },
      [](bool, int) {},
      callable,
      args...);
}

// Functors that treat an entry as a whole tensor must pass
// split_small_lists = false: the foreach reductions index per-tensor outputs by
// start_tensor_this_launch, and a split tensor takes several entries.
template <
    int depth,
    bool split_small_lists = true,
    typename T,
    typename... ArgTypes>
void multi_tensor_apply(
    std::vector<std::vector<at::Tensor>>& tensor_lists,
    T callable,
    ArgTypes... args) {
  TORCH_CHECK(
      tensor_lists.size() == depth,
      "Number of tensor lists has to match the depth.");
  using metadata_t = TensorListMetadata<depth>;
  metadata_t tensorListMeta;
  tensorListMeta.start_tensor_this_launch = 0;

  int64_t piece_size = kChunkSize;
  if constexpr (split_small_lists) {
    piece_size = multi_tensor_piece_size(
        tensor_lists[0],
        metadata_t::max_tensors_per_launch,
        &multi_tensor_apply_blocks_per_sm<metadata_t, T, ArgTypes...>);
  }
  multi_tensor_apply_entries<depth>(
      tensor_lists,
      tensorListMeta,
      piece_size,
      [](int, size_t) {},
      [&](bool continues, int tensors_started) {
        tensorListMeta.start_tensor_this_launch =
            continues ? tensors_started - 1 : tensors_started;
      },
      callable,
      args...);
}

template <int depth, typename T, typename... ArgTypes>
void multi_tensor_apply_for_fused_optimizer(
    std::vector<std::vector<at::Tensor>>& tensor_lists,
    at::TensorList state_steps,
    T callable,
    ArgTypes... args) {
  TORCH_CHECK(
      tensor_lists.size() == depth,
      "Number of tensor lists has to match the depth");
  using metadata_t = FusedOptimizerTensorListMetadata<depth>;
  metadata_t tensorListMeta;
  size_t state_step_index = state_steps.size();
  const void* state_step = nullptr;

  const int64_t piece_size = multi_tensor_piece_size(
      tensor_lists[0],
      metadata_t::max_tensors_per_launch,
      &multi_tensor_apply_blocks_per_sm<metadata_t, T, ArgTypes...>);
  multi_tensor_apply_entries<depth>(
      tensor_lists,
      tensorListMeta,
      piece_size,
      [&](int entry, size_t t) {
        if (t != state_step_index) {
          state_step = state_steps[t].const_data_ptr();
          state_step_index = t;
        }
        tensorListMeta.state_steps_addresses[entry] = state_step;
      },
      [](bool, int) {},
      callable,
      args...);
}

} // namespace at::native
