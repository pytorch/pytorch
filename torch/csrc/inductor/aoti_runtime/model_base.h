#pragma once
#ifdef _WIN32
#include <torch/headeronly/util/win32-headers.h>
#include <functional> // std::function
#if defined(_OPENMP) && defined(_MSC_VER) && !defined(__clang__) && \
    !defined(_OPENMP_LLVM_RUNTIME)
#include <omp.h>
#endif
#ifdef USE_MMAP_SELF
#include <errno.h>
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>

#define PROT_READ 0x1
#define PROT_WRITE 0x2
#define PROT_EXEC 0x4

#define MAP_SHARED 0x01
#define MAP_PRIVATE 0x02
#define MAP_FAILED ((void*)-1)

#define SEEK_SET 0
#define SEEK_CUR 1
#define SEEK_END 2

struct Dl_info {
  char dli_fname[MAX_PATH]; /**< Filename of defining object */
  void* dli_fbase; /**< Load address of that object */
  const char* dli_sname; /**< Name of nearest lower symbol */
  void* dli_saddr; /**< Exact value of nearest symbol */
};
typedef struct Dl_info Dl_info;

int dladdr(const void* addr, Dl_info* info) {
  // only returns filename, FWIW.
  CHAR tpath[MAX_PATH];
  MEMORY_BASIC_INFORMATION mbi;
  char* path;
  char* tmp;
  size_t length;
  int ret = 0;

  if (!info)
    return 0;

  HMODULE hModule;
  if (!GetModuleHandleExA(
          GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
          (LPCSTR)addr,
          &hModule) ||
      hModule == NULL)
    return 0;

  ret = GetModuleFileNameA(hModule, (LPSTR)&tpath, MAX_PATH);
  if (!ret)
    return 0;

  path = tpath;

  length = strlen(path);
  if (length >= MAX_PATH) {
    length = MAX_PATH - 1;
    path[MAX_PATH - 1] = '\0';
  }

  tmp = path;
  while (*tmp) {
    if (*tmp == '\\')
      *tmp = '/';
    tmp++;
  }

  memcpy(info->dli_fname, path, length + 1);
  info->dli_fbase = hModule;
  info->dli_sname = NULL;
  info->dli_saddr = NULL;
  return 1;
}

static DWORD get_creation_disposition(int flags) {
  if (flags & O_CREAT) {
    if (flags & O_EXCL)
      return CREATE_NEW;
    if (flags & O_TRUNC)
      return CREATE_ALWAYS;
    return OPEN_ALWAYS;
  }
  if (flags & O_TRUNC)
    return TRUNCATE_EXISTING;
  return OPEN_EXISTING;
}

#define O_ACCMODE 03
#define O_RDONLY 00
#define O_WRONLY 01
#define O_RDWR 02

static DWORD get_access_mode(int flags) {
  switch (flags & O_ACCMODE) {
    case O_RDONLY:
      return GENERIC_READ;
    case O_WRONLY:
      return GENERIC_WRITE;
    case O_RDWR:
      return GENERIC_READ | GENERIC_WRITE;
    default:
      return GENERIC_READ;
  }
}
#ifndef O_DSYNC
#define O_DSYNC 00010000 /* used to be O_SYNC, see below */
#endif

#ifndef O_SYNC
#define __O_SYNC 04000000
#define O_SYNC (__O_SYNC | O_DSYNC)
#endif

int open(char* pathname, int flags) {
  DWORD dwDesiredAccess = get_access_mode(flags);
  DWORD dwCreationDisposition = get_creation_disposition(flags);
  DWORD dwShareMode = FILE_SHARE_READ | FILE_SHARE_WRITE;
  DWORD dwFlagsAndAttributes = FILE_ATTRIBUTE_NORMAL;

  if (flags & O_SYNC) {
    dwFlagsAndAttributes |= FILE_FLAG_WRITE_THROUGH;
  }

  if (flags & O_SEQUENTIAL) {
    dwFlagsAndAttributes |= FILE_FLAG_SEQUENTIAL_SCAN;
  }

  if (flags & O_RANDOM) {
    dwFlagsAndAttributes |= FILE_FLAG_RANDOM_ACCESS;
  }

  HANDLE hFile = CreateFileA(
      pathname,
      dwDesiredAccess,
      dwShareMode,
      NULL,
      dwCreationDisposition,
      dwFlagsAndAttributes,
      NULL);

  if (hFile == INVALID_HANDLE_VALUE) {
    switch (GetLastError()) {
      case ERROR_FILE_NOT_FOUND:
        errno = ENOENT;
        break;
      case ERROR_PATH_NOT_FOUND:
        errno = ENOTDIR;
        break;
      case ERROR_ACCESS_DENIED:
        errno = EACCES;
        break;
      case ERROR_FILE_EXISTS:
        errno = EEXIST;
        break;
      case ERROR_TOO_MANY_OPEN_FILES:
        errno = EMFILE;
        break;
      default:
        errno = EIO;
    }
    return -1;
  }

  int fd = _open_osfhandle((intptr_t)hFile, flags);
  if (fd == -1) {
    CloseHandle(hFile);
    errno = EMFILE;
    return -1;
  }

  if (flags & O_APPEND) {
    if (_lseeki64(fd, 0, SEEK_END) == -1) {
      int saved_errno = errno;
      _close(fd);
      errno = saved_errno;
      return -1;
    }
  }

  return fd;
}

int close(int fd) {
  return _close(fd);
}

void* mmap(
    void* addr,
    size_t length,
    int prot,
    int flags,
    int fd,
    off_t offset) {
  HANDLE hFile = (HANDLE)_get_osfhandle(fd);
  if (hFile == INVALID_HANDLE_VALUE) {
    errno = EBADF;
    return MAP_FAILED;
  }

  DWORD flProtect;
  if (prot & PROT_WRITE) {
    flProtect = PAGE_READWRITE;
  } else if (prot & PROT_READ) {
    flProtect = PAGE_READONLY;
  } else {
    flProtect = PAGE_NOACCESS;
  }

  flProtect = PAGE_READONLY;

  DWORD dwDesiredAccess = 0;
  if (prot & PROT_READ)
    dwDesiredAccess |= FILE_MAP_READ;
  if (prot & PROT_WRITE)
    dwDesiredAccess |= FILE_MAP_WRITE;
  if (prot & PROT_EXEC)
    dwDesiredAccess |= FILE_MAP_EXECUTE;

  dwDesiredAccess = FILE_MAP_READ;

  SYSTEM_INFO SysInfo;
  GetSystemInfo(&SysInfo);
  DWORD dwSysGran = SysInfo.dwAllocationGranularity;

  DWORD dwFileMapStart = (offset / dwSysGran) * dwSysGran;
  DWORD dwMapViewSize = (offset % dwSysGran) + length;
  DWORD dwFileMapSize = offset + length;
  int iViewDelta = offset - dwFileMapStart;

  HANDLE hMapping =
      CreateFileMapping(hFile, NULL, flProtect, 0, dwFileMapSize, NULL);

  if (!hMapping) {
    DWORD dwErrCode = GetLastError();
    errno = EACCES;
    return MAP_FAILED;
  }

  void* lpMapAddress = MapViewOfFileEx(
      hMapping, dwDesiredAccess, 0, dwFileMapStart, dwMapViewSize, addr);
  if (!lpMapAddress) {
    DWORD dwErrCode = GetLastError();
    errno = EINVAL;
  }

  void* pData = (char*)lpMapAddress + iViewDelta;

  CloseHandle(hMapping);

  if (!lpMapAddress) {
    return MAP_FAILED;
  }

  return pData;
}

// length is ignored: this shim only supports unmapping a whole view.
int munmap(void* addr, size_t length) {
  // mmap rounds the file offset down to dwAllocationGranularity and returns
  // lpMapAddress + iViewDelta, so addr can point into the middle of the view
  // while UnmapViewOfFile requires the allocation base. VirtualQuery also
  // succeeds for freed and heap addresses, so check that this really is a
  // mapped view before unmapping it. Validation failures report EFAULT and an
  // unmap failure reports EINVAL, so that the caller's strerror() output
  // distinguishes a bad pointer from a genuine unmap error.
  MEMORY_BASIC_INFORMATION mbi{};
  if (VirtualQuery(addr, &mbi, sizeof(mbi)) == 0 || mbi.State == MEM_FREE ||
      mbi.Type != MEM_MAPPED) {
    errno = EFAULT;
    return -1;
  }
  if (!UnmapViewOfFile(mbi.AllocationBase)) {
    errno = EINVAL;
    return -1;
  }
  return 0;
}
#endif // USE_MMAP_SELF
#else // !_WIN32
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#endif
#endif // _WIN32

#include <fcntl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

// WARNING: Be careful when adding new includes here. This header will be used
// in model.so, and should not refer to any aten/c10 headers except the stable
// C ABI defined in torch/csrc/inductor/aoti_torch/c/shim.h. The same rule
// applies to other files under torch/csrc/inductor/aoti_runtime/.
#include <torch/csrc/inductor/aoti_runtime/device_utils.h>
#ifdef USE_CUDA
#include <torch/csrc/inductor/aoti_runtime/cudagraph_manager.h>
#endif // USE_CUDA
#ifdef USE_MPS
#include <torch/csrc/inductor/aoti_torch/c/shim_mps.h>
#endif // USE_MPS
#ifdef USE_XPU
#include <torch/csrc/inductor/aoti_runtime/utils_xpu.h>
#else
#include <torch/csrc/inductor/aoti_runtime/utils.h>
#endif // USE_XPU
#ifdef USE_MTIA
#include <torch/csrc/inductor/aoti_runtime/utils_mtia.h>
#endif // USE_MTIA

// A PrivateUse1 backend defines USE_PRIVATEUSE1 through
// DeviceInterface.get_cpp_device_options.
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0 && defined(USE_PRIVATEUSE1)
#include <torch/csrc/stable/c/shim.h>
#define AOTI_USE_PRIVATEUSE1
#endif
#include <torch/csrc/inductor/aoti_runtime/constant_type.h>

#if defined(USE_CUDA) && defined(USE_ROCM) && \
    TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
// On Windows the shim.h declaration is used; it links through torch_hip.lib.
#ifndef _WIN32
// Weak, so that a model .so still loads into a libtorch without this function.
// Its address is then null and sharedConstantsH2DStream() uses a stream of its
// own instead.
extern "C" __attribute__((weak)) AOTITorchError
aoti_torch_get_constants_copy_cuda_stream(
    int32_t device_index,
    void** ret_stream);
#endif
#define AOTI_HAS_CONSTANTS_COPY_STREAM_SHIM 1
#endif

// At codegen time, we write out a binary file called constants.bin.
// We then turn the raw binary to an object file that exposes this
// symbol and link it into the final .so.
// For information on the binary format, see `man objcopy`, under
// the "binary-architecture" flag:
// https://man7.org/linux/man-pages/man1/objcopy.1.html
// todo: use #embed in C++ 23 once available
// The constants are NOT readonly because they may be mutated.
// NOLINTNEXTLINE(*array*)
extern uint8_t _binary_constants_bin_start[];
// NOLINTNEXTLINE(*array*)
extern uint8_t _binary_constants_bin_end[];

#if defined(USE_CUDA) || defined(USE_XPU)
// Compute required blob size with 64-alignment if on GPU.
#define AOTI_CONST_ALIGNMENT 64
#else
// Use 64-alignment (use something >=64)for better performance on CPU.
#define AOTI_CONST_ALIGNMENT 64
#endif

namespace torch::aot_inductor {
inline void setUsePinnedAsyncConstantsCopy(bool enabled);
inline bool usePinnedAsyncConstantsCopy();
inline void setPinnedAsyncConstantsCopyStageBufferBytes(size_t bytes);
inline size_t pinnedAsyncConstantsCopyStageBufferBytes();
inline void setPinnedAsyncConstantsCopyCpuThreads(size_t threads);
inline size_t pinnedAsyncConstantsCopyCpuThreads();
} // namespace torch::aot_inductor

// S646785: env-gated logging for the AOTI constant-load pipeline. Emits when
// the AOTI_LOG_LOADING env var is set so [AOTI_LOAD] markers are greppable in
// trainer logs without rebuilding.
#define AOTI_LOG_LOADING(msg)                                                  \
  do {                                                                         \
    static const bool _aoti_log_ = std::getenv("AOTI_LOG_LOADING") != nullptr; \
    if (_aoti_log_) {                                                          \
      std::cerr << "[AOTI_LOAD] " << msg << '\n';                              \
    }                                                                          \
  } while (0)

namespace {

using RAIIDataPtr = std::unique_ptr<void, std::function<void(void*)>>;
// PinnedStagingPool (below) owns pinned host blocks via this RAII type from
// the surrounding torch::aot_inductor namespace. Bring it in by name so the
// anonymous-namespace class body can use it unqualified.
using torch::aot_inductor::RAIIAtenTensorHandle;

#ifdef USE_CUDA

// Per-device, non-blocking H2D stream used by every PinnedStagingPool.
//
// A stream must NOT be created per pool. On ROCm, destroying a stream that is
// not CU-masked does not release its hsa_queue_t: it stays in the device's
// queue pool until the process exits. One stream per constant load, in-place
// update or model .so therefore ratchets the process up to GPU_MAX_HW_QUEUES
// and never gives the queues back (on MI300X with ROCm 7.0, 24 cycles of
// creating, using and destroying a stream took the pool from 0 to the cap of
// 16). Once the pool saturates at the cap, every queue above the four MI300X
// scheduling pipes adds queue-switch overhead to serving streams.
//
// On ROCm the stream comes from libtorch
// (aoti_torch_get_constants_copy_cuda_stream), which creates it once per
// device and never destroys it, so the process holds exactly one extra queue
// per device no matter how many models, loads or updates run. The statics
// below are this .so's own: they are used on CUDA, where a stream per model
// .so costs no hardware queue, and on ROCm against a libtorch without that
// function, in which case every loaded model .so holds one stream per device.
// Returns nullptr when the device cannot be resolved or stream creation fails,
// so callers fall back to the synchronous copy path.
//
// Creation is retried on a later call if it fails, rather than latched with
// call_once: these processes are long-lived and serve many loads, so a
// transient failure must not disable the staged path for the process lifetime.
// The map is keyed by device rather than a fixed-size array so no device count
// is baked in. The lock is uncontended in practice -- it is taken once per pool
// construction (per constant load or update), never on a per-chunk path.
inline cudaStream_t sharedConstantsH2DStream() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }

#ifdef AOTI_HAS_CONSTANTS_COPY_STREAM_SHIM
#ifndef _WIN32
  if (aoti_torch_get_constants_copy_cuda_stream != nullptr)
#endif
  {
    void* process_stream = nullptr;
    if (aoti_torch_get_constants_copy_cuda_stream(device, &process_stream) ==
            AOTI_TORCH_SUCCESS &&
        process_stream != nullptr) {
      AOTI_LOG_LOADING(
          "PinnedStagingPool: using process-wide H2D stream "
          << process_stream << " for device " << device);
      return static_cast<cudaStream_t>(process_stream);
    }
    AOTI_LOG_LOADING(
        "PinnedStagingPool: process-wide H2D stream unavailable for device "
        << device << "; using this model's own");
  }
#endif

  static std::mutex mutex;
  static std::unordered_map<int, cudaStream_t> streams;

  std::lock_guard<std::mutex> guard(mutex);
  // Value-initializes to nullptr on first use of this device.
  cudaStream_t& stream = streams[device];
  if (stream == nullptr) {
    cudaStream_t created = nullptr;
    cudaError_t rc = cudaStreamCreateWithFlags(&created, cudaStreamNonBlocking);
    if (rc == cudaSuccess) {
      stream = created;
      AOTI_LOG_LOADING(
          "PinnedStagingPool: created shared H2D stream for device "
          << device << " (one per device, reused for all constant copies)");
    } else {
      (void)cudaGetLastError();
      AOTI_LOG_LOADING(
          "PinnedStagingPool: stream creation failed for device "
          << device << " rc=" << rc << " (" << cudaGetErrorString(rc)
          << "); falling back to sync copy, will retry on next call");
    }
  }
  return stream;
}

struct StageCopyTask {
  uint8_t* dst;
  const uint8_t* src;
  size_t size;
};

// Per-load worker pool used only to fill pinned staging buffers. The caller
// participates as worker 0, so num_threads is the total number of copy threads.
// Workers live for the PinnedStagingPool lifetime to avoid per-window thread
// creation overhead.
class ParallelStageCopyPool {
 public:
  static std::unique_ptr<ParallelStageCopyPool> tryCreate(size_t num_threads) {
    if (num_threads <= 1) {
      return nullptr;
    }
    try {
      auto pool = std::unique_ptr<ParallelStageCopyPool>(
          new ParallelStageCopyPool(num_threads));
      if (!pool->startWorkers()) {
        return nullptr;
      }
      return pool;
    } catch (...) {
      return nullptr;
    }
  }

  void copy(const std::vector<StageCopyTask>& tasks) {
    if (tasks.empty()) {
      return;
    }

    ++parallel_windows_;

    {
      std::lock_guard<std::mutex> guard(mutex_);
      tasks_ = &tasks;
      next_task_.store(0, std::memory_order_relaxed);
      completed_workers_ = 0;
      ++generation_;
    }
    work_cv_.notify_all();

    copyTasks();

    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(
        lock, [this] { return completed_workers_ == workers_.size(); });
    tasks_ = nullptr;
  }

  size_t parallelWindows() const {
    return parallel_windows_;
  }

  ~ParallelStageCopyPool() {
    {
      std::lock_guard<std::mutex> guard(mutex_);
      stop_ = true;
    }
    work_cv_.notify_all();
    for (auto& worker : workers_) {
      if (worker.joinable()) {
        worker.join();
      }
    }
  }

  ParallelStageCopyPool(const ParallelStageCopyPool&) = delete;
  ParallelStageCopyPool& operator=(const ParallelStageCopyPool&) = delete;
  ParallelStageCopyPool(ParallelStageCopyPool&&) = delete;
  ParallelStageCopyPool& operator=(ParallelStageCopyPool&&) = delete;

 private:
  explicit ParallelStageCopyPool(size_t num_threads)
      : num_threads_(num_threads) {}

  bool startWorkers() noexcept {
    try {
      workers_.reserve(num_threads_ - 1);
      for (size_t index = 1; index < num_threads_; ++index) {
        workers_.emplace_back([this] { workerMain(); });
      }
      return true;
    } catch (...) {
      {
        std::lock_guard<std::mutex> guard(mutex_);
        stop_ = true;
      }
      work_cv_.notify_all();
      for (auto& worker : workers_) {
        if (worker.joinable()) {
          worker.join();
        }
      }
      workers_.clear();
      return false;
    }
  }

  void workerMain() {
    size_t observed_generation = 0;
    while (true) {
      {
        std::unique_lock<std::mutex> lock(mutex_);
        work_cv_.wait(lock, [this, &observed_generation] {
          return stop_ || generation_ != observed_generation;
        });
        if (stop_) {
          return;
        }
        observed_generation = generation_;
      }

      copyTasks();

      {
        std::lock_guard<std::mutex> guard(mutex_);
        ++completed_workers_;
      }
      done_cv_.notify_one();
    }
  }

  void copyTasks() {
    while (true) {
      const size_t index = next_task_.fetch_add(1, std::memory_order_relaxed);
      if (index >= tasks_->size()) {
        return;
      }
      const StageCopyTask& task = (*tasks_)[index];
      std::memcpy(task.dst, task.src, task.size);
    }
  }

  const size_t num_threads_;
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable work_cv_;
  std::condition_variable done_cv_;
  bool stop_{false};
  size_t generation_{0};
  size_t completed_workers_{0};
  const std::vector<StageCopyTask>* tasks_{nullptr};
  std::atomic<size_t> next_task_{0};
  size_t parallel_windows_{0};
};

// RAII ping-pong pinned staging pool for non-blocking H2D copies of AOTI
// constants without triggering CUDA/HIP's device-wide implicit sync.
//
// Synchronous cudaMemcpy(H2D) from pageable host memory (the .so-embedded
// constants region, mmap'd by dlopen) performs a device-wide implicit
// synchronize per the CUDA/HIP spec, stalling concurrent inference streams.
//
// We avoid that by staging pageable -> pinned (CPU memcpy) and issuing
// cudaMemcpyAsync(pinned -> device) on the shared per-device non-blocking
// stream above. Two pinned staging buffers ping-pong via cudaEvents so CPU
// fill of one buffer overlaps GPU H2D from the other. Pools that overlap in
// time and use the same stream serialize their copies; that costs little,
// since they would contend for the same host-to-device link anyway. Because
// the stream is not ordered with the default or the current stream, each pool
// first makes it wait for the work already queued on both (see
// waitForQueuedWork()).
//
// Pinned host buffers are allocated via the stable C ABI
// aoti_torch_empty_strided_pinned, which routes through ATen's cached
// pinned host allocator (at::getPinnedMemoryAllocator). That allocator
// keeps freed blocks in a process-wide pool, so back-to-back model loads
// reuse buffers instead of paying cudaHostAlloc/cudaFreeHost per call.
//
// Host-locked memory is bounded at 2 * AOTI_COPY_STAGE_BUFFER_BYTES per live
// pool (default 2 * 64 MiB = 128 MiB), independent of model size.
class PinnedStagingPool {
 public:
  static constexpr size_t kDefaultBufferBytes = 64ULL * 1024 * 1024;
  static constexpr size_t kMaxCpuCopyThreads = 16;

  // Returns nullptr on pinned-host alloc / stream / event creation failure
  // so callers can fall back to the synchronous copy path.
  static std::unique_ptr<PinnedStagingPool> tryCreate(
      size_t buffer_bytes,
      bool use_copy_tasks,
      size_t cpu_copy_threads) {
    std::unique_ptr<PinnedStagingPool> pool(new PinnedStagingPool());
    pool->buffer_bytes_ = buffer_bytes;
    pool->use_copy_tasks_ = use_copy_tasks;
    pool->cpu_copy_threads_ =
        use_copy_tasks ? std::max<size_t>(cpu_copy_threads, 1) : 1;
    // Borrowed, not owned: shared per-device stream, never destroyed.
    pool->stream_ = sharedConstantsH2DStream();
    if (pool->stream_ == nullptr) {
      AOTI_LOG_LOADING(
          "PinnedStagingPool: shared per-device H2D stream unavailable; "
          "falling back to sync copy");
      return nullptr;
    }
    if (!pool->waitForQueuedWork()) {
      return nullptr;
    }
    cudaError_t rc = cudaSuccess;
    const int64_t sizes = static_cast<int64_t>(buffer_bytes);
    const int64_t strides = 1;
    for (int i = 0; i < 2; ++i) {
      rc = cudaEventCreateWithFlags(&pool->events_[i], cudaEventDisableTiming);
      if (rc != cudaSuccess) {
        (void)cudaGetLastError();
        AOTI_LOG_LOADING(
            "PinnedStagingPool: cudaEventCreateWithFlags failed rc="
            << rc << "; falling back to sync copy");
        return nullptr;
      }
      AtenTensorHandle handle = nullptr;
      AOTITorchError trc = aoti_torch_empty_strided_pinned(
          /*ndim=*/1,
          &sizes,
          &strides,
          aoti_torch_dtype_uint8(),
          aoti_torch_device_type_cpu(),
          /*device_index=*/0,
          &handle);
      if (trc != AOTI_TORCH_SUCCESS || handle == nullptr) {
        AOTI_LOG_LOADING(
            "PinnedStagingPool: aoti_torch_empty_strided_pinned("
            << buffer_bytes << ") failed trc=" << trc
            << "; falling back to sync copy");
        return nullptr;
      }
      pool->stage_tensors_[i] = RAIIAtenTensorHandle(handle);
      trc = aoti_torch_get_data_ptr(
          pool->stage_tensors_[i].get(), &pool->stage_[i]);
      if (trc != AOTI_TORCH_SUCCESS || pool->stage_[i] == nullptr) {
        AOTI_LOG_LOADING(
            "PinnedStagingPool: aoti_torch_get_data_ptr failed trc="
            << trc << "; falling back to sync copy");
        return nullptr;
      }
    }
    if (pool->cpu_copy_threads_ > 1) {
      pool->cpu_copy_pool_ =
          ParallelStageCopyPool::tryCreate(pool->cpu_copy_threads_);
      if (pool->cpu_copy_pool_ == nullptr) {
        AOTI_LOG_LOADING(
            "PinnedStagingPool: failed to create CPU copy worker pool; "
            "falling back to one CPU copy thread");
        pool->cpu_copy_threads_ = 1;
      }
    }
    AOTI_LOG_LOADING(
        "PinnedStagingPool: allocated 2x"
        << (buffer_bytes / (size_t{1024} * 1024))
        << " MiB pinned staging buffers via cached pinned host allocator; "
        << "copy_tasks=" << pool->use_copy_tasks_
        << " cpu_copy_threads=" << pool->cpu_copy_threads_);
    return pool;
  }

  // Copy host ranges through ping-pong pinned buffers. Eligible initial loads
  // collect disjoint CPU copy tasks until a staging window is full, execute
  // them with one barrier, and then issue one asynchronous H2D copy. Other
  // paths retain the existing per-range behavior.
  // Caller-owned dst must remain valid until the destructor synchronizes.
  void copyH2DViaStage(void* dst, const void* src, size_t total) {
    if (use_copy_tasks_) {
      enqueueCopyTasks(dst, src, total);
      return;
    }

    const auto* src_bytes = static_cast<const uint8_t*>(src);
    auto* dst_bytes = static_cast<uint8_t*>(dst);
    size_t offset = 0;
    while (offset < total) {
      const size_t chunk = std::min(buffer_bytes_, total - offset);
      // Wait for GPU to release this staging buffer.
      AOTI_RUNTIME_CUDA_CHECK(cudaEventSynchronize(events_[buf_]));
      std::memcpy(stage_[buf_], src_bytes + offset, chunk);
      submitCurrentBuffer(dst_bytes + offset, chunk);
      ++h2d_copies_;
      copied_bytes_ += chunk;
      buf_ ^= 1;
      offset += chunk;
    }
  }

  cudaStream_t stream() const {
    return stream_;
  }

  // Wait for this pool's copies and surface any error from a previously issued
  // async copy (cudaMemcpyAsync failures are reported lazily at the sync).
  // Call before destroying the pool so a failed load is not silently swallowed
  // by the no-throw destructor and passed downstream as a populated buffer.
  //
  // Waits on this pool's own events rather than synchronizing the shared
  // stream, so copies queued after this pool's (by another pool on the same
  // stream) do not gate it and their errors are not reported here. Each event
  // is recorded after the last copy out of its buffer, so waiting on both
  // covers every copy this pool issued, and whatever was queued on the stream
  // before them.
  // cudaEventSynchronize on a never-recorded event returns immediately, which
  // is the correct no-op for a pool that copied nothing.
  void finish() {
    if (use_copy_tasks_) {
      flushPending();
    }
    for (cudaEvent_t event : events_) {
      if (event != nullptr) {
        AOTI_RUNTIME_CUDA_CHECK(cudaEventSynchronize(event));
      }
    }
    AOTI_LOG_LOADING(
        "PinnedStagingPool: completed "
        << copied_bytes_ << " bytes in " << h2d_copies_
        << " H2D submissions using " << cpu_copy_threads_
        << " CPU copy thread(s); "
        << (cpu_copy_pool_ != nullptr ? cpu_copy_pool_->parallelWindows() : 0)
        << " staging window(s) copied in parallel as " << parallel_copy_tasks_
        << " task(s)");
  }

  ~PinnedStagingPool() {
    // Best-effort cleanup: never throw from a destructor, but log rc on
    // failure so leaks are visible in production. Stop CPU workers, then wait
    // for in-flight async H2D before the pinned buffers are returned to ATen's
    // cached allocator. Members are destroyed after this body returns, in
    // reverse declaration order; stage_tensors_ is last-declared so it runs
    // first among members.
    //
    // stream_ is borrowed from sharedConstantsH2DStream() and is deliberately
    // NOT destroyed here; see that function for why destroying it would leak
    // an hsa_queue_t on ROCm. Wait on this pool's own events rather than
    // synchronizing the shared stream, so copies queued after this pool's do
    // not gate this destructor.
    if (pending_bytes_ != 0) {
      AOTI_LOG_LOADING(
          "~PinnedStagingPool: destroyed with "
          << pending_bytes_
          << " unflushed staged bytes; finish() was not called");
    }
    // A failed CPU-side synchronization primitive must not let pinned tensors
    // destruct while a worker can still be writing them.
    cpu_copy_pool_.reset();
    for (int i = 0; i < 2; ++i) {
      if (events_[i] == nullptr) {
        continue;
      }
      cudaError_t rc = cudaEventSynchronize(events_[i]);
      if (rc != cudaSuccess) {
        AOTI_LOG_LOADING(
            "~PinnedStagingPool: cudaEventSynchronize buf="
            << i << " failed rc=" << rc << " (" << cudaGetErrorString(rc)
            << ")");
      }
      rc = cudaEventDestroy(events_[i]);
      if (rc != cudaSuccess) {
        AOTI_LOG_LOADING(
            "~PinnedStagingPool: cudaEventDestroy buf="
            << i << " failed rc=" << rc << " (" << cudaGetErrorString(rc)
            << ")");
      }
    }
    for (cudaEvent_t event : order_events_) {
      if (event != nullptr) {
        (void)cudaEventDestroy(event);
      }
    }
    // Clear any error left by best-effort cleanup.
    (void)cudaGetLastError();
  }

  PinnedStagingPool(const PinnedStagingPool&) = delete;
  PinnedStagingPool& operator=(const PinnedStagingPool&) = delete;
  PinnedStagingPool(PinnedStagingPool&&) = delete;
  PinnedStagingPool& operator=(PinnedStagingPool&&) = delete;

 private:
  static constexpr size_t kMinBytesPerThread = 1ULL * 1024 * 1024;

  PinnedStagingPool() = default;

  // Makes stream_ wait for the work already queued on the default stream and
  // on the current stream. The copies may overwrite constants that queued
  // kernels still read: an in-place update right after a run, or an update of
  // the inactive buffer right after a swap. A synchronous cudaMemcpy on the
  // default stream is ordered after such work; stream_ is non-blocking, so it
  // is not unless it waits. Uses its own events rather than events_, whose
  // records gate reuse of the staging buffers. Returns false when the wait
  // cannot be set up, so the caller falls back to the synchronous copy.
  bool waitForQueuedWork() {
    int device = 0;
    void* current_stream = nullptr;
    if (cudaGetDevice(&device) != cudaSuccess ||
        aoti_torch_get_current_cuda_stream(device, &current_stream) !=
            AOTI_TORCH_SUCCESS) {
      (void)cudaGetLastError();
      AOTI_LOG_LOADING(
          "PinnedStagingPool: current stream unavailable; "
          "falling back to sync copy");
      return false;
    }
    const std::array<cudaStream_t, 2> queued_streams{
        nullptr, static_cast<cudaStream_t>(current_stream)};
    for (size_t i = 0; i < queued_streams.size(); ++i) {
      if (i > 0 && queued_streams[i] == queued_streams[0]) {
        break;
      }
      cudaError_t rc =
          cudaEventCreateWithFlags(&order_events_[i], cudaEventDisableTiming);
      if (rc == cudaSuccess) {
        rc = cudaEventRecord(order_events_[i], queued_streams[i]);
      }
      if (rc == cudaSuccess) {
        rc = cudaStreamWaitEvent(stream_, order_events_[i], 0);
      }
      if (rc != cudaSuccess) {
        (void)cudaGetLastError();
        AOTI_LOG_LOADING(
            "PinnedStagingPool: waiting for queued work failed rc="
            << rc << " (" << cudaGetErrorString(rc)
            << "); falling back to sync copy");
        return false;
      }
    }
    return true;
  }

  void acquireCurrentBuffer() {
    if (!current_buffer_acquired_) {
      AOTI_RUNTIME_CUDA_CHECK(cudaEventSynchronize(events_[buf_]));
      current_buffer_acquired_ = true;
    }
  }

  void submitCurrentBuffer(void* dst, size_t size) {
    AOTI_RUNTIME_CUDA_CHECK(cudaMemcpyAsync(
        dst, stage_[buf_], size, cudaMemcpyHostToDevice, stream_));
    const cudaError_t record_rc = cudaEventRecord(events_[buf_], stream_);
    if (record_rc != cudaSuccess) {
      // The async copy may already be reading the staging buffer. If event
      // recording fails, synchronize the stream before propagating the error
      // so exception unwinding cannot return that buffer to the pinned cache
      // while DMA is still in flight.
      const cudaError_t sync_rc = cudaStreamSynchronize(stream_);
      if (sync_rc != cudaSuccess) {
        AOTI_LOG_LOADING(
            "PinnedStagingPool: cudaStreamSynchronize after failed "
            "cudaEventRecord also failed rc="
            << sync_rc << " (" << cudaGetErrorString(sync_rc) << ")");
      }
      AOTI_RUNTIME_CUDA_CHECK(record_rc);
    }
  }

  void appendParallelTasks(const StageCopyTask& task) {
    if (task.size < cpu_copy_threads_ * kMinBytesPerThread) {
      parallel_tasks_.push_back(task);
      return;
    }

    constexpr size_t kAlignment = 64;
    const size_t bytes_per_thread =
        task.size / cpu_copy_threads_ + (task.size % cpu_copy_threads_ != 0);
    const size_t shard_bytes =
        ((bytes_per_thread + kAlignment - 1) / kAlignment) * kAlignment;
    for (size_t offset = 0; offset < task.size; offset += shard_bytes) {
      const size_t size = std::min(shard_bytes, task.size - offset);
      parallel_tasks_.push_back({task.dst + offset, task.src + offset, size});
    }
  }

  void executePendingTasks() {
    if (cpu_copy_pool_ == nullptr ||
        pending_copy_bytes_ < cpu_copy_threads_ * kMinBytesPerThread) {
      for (const StageCopyTask& task : pending_tasks_) {
        std::memcpy(task.dst, task.src, task.size);
      }
      return;
    }

    parallel_tasks_.clear();
    for (const StageCopyTask& task : pending_tasks_) {
      appendParallelTasks(task);
    }
    if (parallel_tasks_.size() == 1) {
      const StageCopyTask& task = parallel_tasks_.front();
      std::memcpy(task.dst, task.src, task.size);
      return;
    }
    parallel_copy_tasks_ += parallel_tasks_.size();
    cpu_copy_pool_->copy(parallel_tasks_);
  }

  void flushPending() {
    if (pending_bytes_ == 0) {
      return;
    }
    executePendingTasks();
    submitCurrentBuffer(pending_dst_begin_, pending_bytes_);
    ++h2d_copies_;
    copied_bytes_ += pending_bytes_;
    pending_dst_begin_ = nullptr;
    pending_bytes_ = 0;
    pending_copy_bytes_ = 0;
    pending_tasks_.clear();
    current_buffer_acquired_ = false;
    buf_ ^= 1;
  }

  void enqueueCopyTasks(void* dst, const void* src, size_t total) {
    auto* dst_bytes = static_cast<uint8_t*>(dst);
    auto* src_bytes = static_cast<const uint8_t*>(src);
    size_t remaining = total;

    while (remaining > 0) {
      if (pending_bytes_ == 0) {
        acquireCurrentBuffer();
        pending_dst_begin_ = dst_bytes;
      } else {
        const auto* pending_dst_end = pending_dst_begin_ + pending_bytes_;
        if (dst_bytes < pending_dst_end) {
          // Overlapping or out-of-order destinations cannot share one
          // contiguous H2D submission. Preserve correctness by flushing.
          flushPending();
          continue;
        }

        const size_t gap = static_cast<size_t>(dst_bytes - pending_dst_end);
        const size_t available = buffer_bytes_ - pending_bytes_;
        const size_t expected_gap =
            (AOTI_CONST_ALIGNMENT -
             reinterpret_cast<uintptr_t>(pending_dst_end) %
                 AOTI_CONST_ALIGNMENT) %
            AOTI_CONST_ALIGNMENT;
        // Only include the exact padding inserted by compute_constant_blob().
        // Any other gap may contain a live constant and requires a new window.
        if (gap != expected_gap || gap > available) {
          flushPending();
          continue;
        }

        if (gap > 0) {
          // Coalescing copies the inter-constant alignment padding along with
          // the constants, so the padding is zero-filled here. The per-range
          // path left it holding whatever cudaMalloc returned; anything that
          // checksums or diffs raw constant blob bytes will see the change.
          std::memset(
              static_cast<uint8_t*>(stage_[buf_]) + pending_bytes_, 0, gap);
          pending_bytes_ += gap;
        }
      }

      const size_t chunk = std::min(buffer_bytes_ - pending_bytes_, remaining);
      if (chunk == 0) {
        flushPending();
        continue;
      }
      pending_tasks_.push_back(
          {static_cast<uint8_t*>(stage_[buf_]) + pending_bytes_,
           src_bytes,
           chunk});
      pending_bytes_ += chunk;
      pending_copy_bytes_ += chunk;
      dst_bytes += chunk;
      src_bytes += chunk;
      remaining -= chunk;

      if (pending_bytes_ == buffer_bytes_) {
        flushPending();
      }
    }
  }

  // Borrowed from sharedConstantsH2DStream(); not owned, never destroyed.
  // Pools that get the same stream serialize their copies; see that function
  // for which pools do.
  cudaStream_t stream_{nullptr};
  std::array<cudaEvent_t, 2> events_{};
  // Recorded on the default and current streams; see waitForQueuedWork().
  std::array<cudaEvent_t, 2> order_events_{};
  // Cached borrowed pointers into stage_tensors_[i] to avoid a shim call
  // per chunk in the hot path.
  std::array<void*, 2> stage_{};
  size_t buffer_bytes_{0};
  int buf_{0};
  bool use_copy_tasks_{false};
  size_t cpu_copy_threads_{1};
  std::unique_ptr<ParallelStageCopyPool> cpu_copy_pool_;
  bool current_buffer_acquired_{false};
  uint8_t* pending_dst_begin_{nullptr};
  size_t pending_bytes_{0};
  size_t pending_copy_bytes_{0};
  std::vector<StageCopyTask> pending_tasks_;
  std::vector<StageCopyTask> parallel_tasks_;
  size_t h2d_copies_{0};
  size_t copied_bytes_{0};
  size_t parallel_copy_tasks_{0};
  // Owns the pinned host allocations via ATen's cached pinned host
  // allocator. Declared last so it is destroyed first among members
  // (after the destructor body has synchronized the stream).
  std::array<RAIIAtenTensorHandle, 2> stage_tensors_{};
};

inline bool envFlagIsEnabled(const char* env) {
  if (env == nullptr || env[0] == '\0') {
    return false;
  }
  std::string value(env);
  std::transform(
      value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
      });
  return value != "0" && value != "false";
}

// Number of CPUs this process is allowed to run on, or 0 when that is not
// known. This mirrors c10::TaskThreadPoolBase::defaultNumThreads, which cannot
// be reused here because this header must not depend on c10. Worth keeping:
// under a cpuset or taskset restriction std::thread::hardware_concurrency()
// still reports the whole host, which is exactly the case where oversubscribing
// hurts.
inline size_t cpuset_cpu_count() {
#if defined(__linux__)
  cpu_set_t cpu_set;
  CPU_ZERO(&cpu_set);
  if (sched_getaffinity(0, sizeof(cpu_set), &cpu_set) == 0) {
    return static_cast<size_t>(CPU_COUNT(&cpu_set));
  }
#endif
  return 0;
}

// Returns a PinnedStagingPool when pinned async constant copies are enabled
// and host pinning succeeds. Returns nullptr otherwise so callers fall back to
// the synchronous copy path. Per-buffer size comes from
// AOTI_COPY_STAGE_BUFFER_BYTES (default 64 MiB). Eligible initial embedded-
// constant loads are coalesced even with one CPU copy thread. Additional CPU
// staging workers are controlled by AOTI_COPY_STAGE_CPU_THREADS or its C API
// setter.
inline std::unique_ptr<PinnedStagingPool> tryMakeConstantsStagingPool(
    bool use_copy_tasks = false) {
  if (!torch::aot_inductor::usePinnedAsyncConstantsCopy()) {
    return nullptr;
  }

  // Resolve env vars once into cached values, not raw getenv pointers. Per
  // POSIX those pointers may be invalidated by setenv/putenv/unsetenv.
  static const size_t env_buffer_bytes = [] {
    const char* env = std::getenv("AOTI_COPY_STAGE_BUFFER_BYTES");
    size_t bytes = PinnedStagingPool::kDefaultBufferBytes;
    if (env != nullptr && env[0] != '\0') {
      try {
        auto parsed = std::stoull(env);
        if (parsed > 0) {
          bytes = static_cast<size_t>(parsed);
        }
      } catch (...) {
        bytes = PinnedStagingPool::kDefaultBufferBytes;
      }
    }
    return bytes;
  }();
  static const size_t env_cpu_copy_threads = [] {
    const char* env = std::getenv("AOTI_COPY_STAGE_CPU_THREADS");
    if (env == nullptr || env[0] == '\0') {
      return size_t{1};
    }
    const std::string value(env);
    const bool all_digits =
        std::all_of(value.begin(), value.end(), [](unsigned char c) {
          return std::isdigit(c) != 0;
        });
    try {
      const size_t threads = all_digits ? std::stoull(value) : 0;
      if (threads > 0) {
        return std::min(threads, PinnedStagingPool::kMaxCpuCopyThreads);
      }
    } catch (const std::exception& error) {
      AOTI_LOG_LOADING(
          "PinnedStagingPool: failed to parse AOTI_COPY_STAGE_CPU_THREADS: "
          << error.what());
    }
    AOTI_LOG_LOADING(
        "PinnedStagingPool: invalid AOTI_COPY_STAGE_CPU_THREADS; "
        "using one CPU copy thread");
    return size_t{1};
  }();

  const size_t explicit_buffer_bytes =
      torch::aot_inductor::pinnedAsyncConstantsCopyStageBufferBytes();
  const size_t buffer_bytes =
      explicit_buffer_bytes > 0 ? explicit_buffer_bytes : env_buffer_bytes;
  const size_t explicit_cpu_copy_threads =
      torch::aot_inductor::pinnedAsyncConstantsCopyCpuThreads();
  // Staging is memory-bandwidth bound, and pools that share the H2D stream
  // serialize their copies, so more copy threads than the process may run on
  // only adds contention.
  size_t max_cpu_copy_threads = PinnedStagingPool::kMaxCpuCopyThreads;
  // hardware_concurrency() is allowed to return 0, and it reports the host
  // topology rather than the CPUs this process is confined to.
  const size_t hardware_threads = std::thread::hardware_concurrency();
  if (hardware_threads > 0) {
    max_cpu_copy_threads = std::min(max_cpu_copy_threads, hardware_threads);
  }
  const size_t cpuset_threads = cpuset_cpu_count();
  if (cpuset_threads > 0) {
    max_cpu_copy_threads = std::min(max_cpu_copy_threads, cpuset_threads);
  }
  const size_t cpu_copy_threads = std::min(
      explicit_cpu_copy_threads > 0 ? explicit_cpu_copy_threads
                                    : env_cpu_copy_threads,
      max_cpu_copy_threads);
  return PinnedStagingPool::tryCreate(
      buffer_bytes, use_copy_tasks, cpu_copy_threads);
}

// NOLINTNEXTLINE(clang-diagnostic-unneeded-internal-declaration)
RAIIDataPtr RAII_gpuMalloc(size_t num_bytes) {
#ifdef AOT_INDUCTOR_USE_CACHING_ALLOCATOR
  // Use caching allocator for allocating GPU memory
  void* data_ptr = nullptr;
  AOTI_TORCH_ERROR_CODE_CHECK(
      aoti_torch_cuda_caching_allocator_raw_alloc(num_bytes, &data_ptr));
  auto deleter = [](void* ptr) noexcept {
    auto err = aoti_torch_cuda_caching_allocator_raw_delete(ptr);
    if (err != AOTI_TORCH_SUCCESS) {
      std::cerr
          << "Failed to free GPU memory in AOTInductor model (caching allocator): error code "
          << err << '\n';
    }
  };
  return RAIIDataPtr(data_ptr, deleter);
#else
  // Use cudaMalloc directly for allocating GPU memory
  void* data_ptr = nullptr;
  AOTI_RUNTIME_CUDA_CHECK(cudaMalloc((void**)&data_ptr, num_bytes));
  auto deleter = [](void* ptr) noexcept {
    auto code = cudaFree(ptr);
    if (code != cudaSuccess) {
      std::cerr << "Failed to free GPU memory in AOTInductor model: "
                << cudaGetErrorString(code) << '\n';
    }
  };
  return RAIIDataPtr(data_ptr, deleter);
#endif
}

#elif defined(USE_XPU)

// NOLINTNEXTLINE(clang-diagnostic-unneeded-internal-declaration)
RAIIDataPtr RAII_gpuMalloc(size_t num_bytes) {
#ifdef AOT_INDUCTOR_USE_CACHING_ALLOCATOR
  // Use caching allocator for allocating GPU memory
  void* data_ptr = nullptr;
  AOTI_TORCH_ERROR_CODE_CHECK(
      aoti_torch_xpu_caching_allocator_raw_alloc(num_bytes, &data_ptr));
  auto deleter = [](void* ptr) noexcept {
    auto err = aoti_torch_xpu_caching_allocator_raw_delete(ptr);
    if (err != AOTI_TORCH_SUCCESS) {
      std::cerr
          << "Failed to free GPU memory in AOTInductor model (caching allocator): error code "
          << err << '\n';
    }
  };
  return RAIIDataPtr(data_ptr, deleter);
#else
  // Use sycl::malloc_device directly for allocating GPU memory
  sycl::queue* queue_ptr = nullptr;
  aoti_torch_get_current_sycl_queue((void**)&queue_ptr);
  void* data_ptr = sycl::malloc_device(num_bytes, *queue_ptr);
  auto deleter = [queue_ptr](void* ptr) { sycl::free(ptr, *queue_ptr); };
  return RAIIDataPtr(data_ptr, deleter);
#endif
}

#elif defined(USE_MPS)

RAIIDataPtr RAII_gpuMalloc(size_t num_bytes) {
  void* data_ptr = nullptr;
  aoti_torch_mps_malloc(&data_ptr, num_bytes);
  auto deleter = [](void* ptr) { aoti_torch_mps_free(ptr); };
  return RAIIDataPtr(data_ptr, deleter);
}

#endif // USE_CUDA

// NOLINTNEXTLINE(clang-diagnostic-unneeded-internal-declaration)
RAIIDataPtr RAII_cpuMalloc(size_t num_bytes) {
  // NOLINTNEXTLINE(cppcoreguidelines-no-malloc)
  void* data_ptr = std::malloc(num_bytes);
  AOTI_RUNTIME_CHECK(
      data_ptr, "Failed to allocate " + std::to_string(num_bytes) + " bytes");
  // NOLINTNEXTLINE(cppcoreguidelines-no-malloc)
  auto deleter = [](void* ptr) { std::free(ptr); };
  return RAIIDataPtr(data_ptr, deleter);
}

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0 && defined(USE_MTIA)
// The stable C ABI has no raw MTIA allocator or memcpy, so the MTIA constant
// blob is the storage of a uint8 tensor, and copies go through aten copy_.
// NOLINTNEXTLINE(clang-diagnostic-unneeded-internal-declaration)
RAIIDataPtr RAII_mtiaMalloc(size_t num_bytes, int32_t device_index) {
  const int64_t size = static_cast<int64_t>(num_bytes);
  const int64_t stride = 1;
  AtenTensorHandle handle = nullptr;
  AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_empty_strided(
      1,
      &size,
      &stride,
      aoti_torch_dtype_uint8(),
      aoti_torch_device_type_mtia(),
      device_index,
      &handle));
  RAIIAtenTensorHandle tensor(handle);
  void* data_ptr = nullptr;
  AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_get_data_ptr(tensor.get(), &data_ptr));
  auto deleter = [handle = tensor.release()](void* /*ptr*/) noexcept {
    auto err = aoti_torch_delete_tensor_object(handle);
    if (err != AOTI_TORCH_SUCCESS) {
      std::cerr
          << "Failed to free MTIA memory in AOTInductor model: error code "
          << err << '\n';
    }
  };
  return RAIIDataPtr(data_ptr, deleter);
}

// NOLINTNEXTLINE(clang-diagnostic-unneeded-internal-declaration)
void mtia_memcpy_h2d(
    void* dst,
    const void* src,
    size_t num_bytes,
    int32_t device_index) {
  const int64_t size = static_cast<int64_t>(num_bytes);
  const int64_t stride = 1;
  AtenTensorHandle dst_handle = nullptr;
  AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_create_tensor_from_blob(
      dst,
      1,
      &size,
      &stride,
      0,
      aoti_torch_dtype_uint8(),
      aoti_torch_device_type_mtia(),
      device_index,
      &dst_handle));
  RAIIAtenTensorHandle dst_tensor(dst_handle);
  AtenTensorHandle src_handle = nullptr;
  AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_create_tensor_from_blob(
      const_cast<void*>(src),
      1,
      &size,
      &stride,
      0,
      aoti_torch_dtype_uint8(),
      aoti_torch_device_type_cpu(),
      0,
      &src_handle));
  RAIIAtenTensorHandle src_tensor(src_handle);
  AOTI_TORCH_ERROR_CODE_CHECK(
      aoti_torch_copy_(dst_handle, src_handle, /*non_blocking=*/0));
}
#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0 && defined(USE_MTIA)

#ifdef AOTI_USE_PRIVATEUSE1
// The stable C ABI has no raw PrivateUse1 allocator or memcpy, so the constant
// blob is the storage of a uint8 tensor from the backend's eager allocator, and
// copies dispatch to the backend's registered copy_ kernel.
// NOLINTNEXTLINE(clang-diagnostic-unneeded-internal-declaration)
RAIIDataPtr RAII_privateuse1Malloc(size_t num_bytes, int32_t device_index) {
  if (num_bytes == 0) {
    return RAIIDataPtr(nullptr, [](void*) {});
  }
  const int64_t size = static_cast<int64_t>(num_bytes);
  const int64_t stride = 1;
  AtenTensorHandle handle = nullptr;
  AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_empty_strided(
      1,
      &size,
      &stride,
      aoti_torch_dtype_uint8(),
      aoti_torch_device_type_privateuse1(),
      device_index,
      &handle));
  RAIIAtenTensorHandle tensor(handle);
  void* data_ptr = nullptr;
  AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_get_data_ptr(tensor.get(), &data_ptr));
  // Constants are laid out at AOTI_CONST_ALIGNMENT-aligned offsets from the
  // blob base, so the allocator must hand out an aligned base.
  AOTI_RUNTIME_CHECK(
      reinterpret_cast<uintptr_t>(data_ptr) % AOTI_CONST_ALIGNMENT == 0,
      "PrivateUse1 allocator returned a constant blob not aligned to " +
          std::to_string(AOTI_CONST_ALIGNMENT) + " bytes");
  auto deleter = [handle = tensor.release()](void* /*ptr*/) noexcept {
    auto err = aoti_torch_delete_tensor_object(handle);
    if (err != AOTI_TORCH_SUCCESS) {
      std::cerr
          << "Failed to free PrivateUse1 memory in AOTInductor model: error code "
          << err << '\n';
    }
  };
  return RAIIDataPtr(data_ptr, deleter);
}

// Copy into a PrivateUse1 device buffer. The source is host memory unless a
// device is given (update_constant_buffer with device tensors). non_blocking=0
// only orders the copy on the current stream, so callers that publish the
// destination to other streams must synchronize the device.
// NOLINTNEXTLINE(clang-diagnostic-unneeded-internal-declaration)
void privateuse1_memcpy(
    void* dst,
    const void* src,
    size_t num_bytes,
    int32_t device_index,
    int32_t src_device_type = aoti_torch_device_type_cpu(),
    int32_t src_device_index = 0) {
  if (num_bytes == 0) {
    return;
  }
  const int64_t size = static_cast<int64_t>(num_bytes);
  const int64_t stride = 1;
  AtenTensorHandle dst_handle = nullptr;
  AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_create_tensor_from_blob(
      dst,
      1,
      &size,
      &stride,
      0,
      aoti_torch_dtype_uint8(),
      aoti_torch_device_type_privateuse1(),
      device_index,
      &dst_handle));
  RAIIAtenTensorHandle dst_tensor(dst_handle);
  AtenTensorHandle src_handle = nullptr;
  AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_create_tensor_from_blob(
      // NOLINTNEXTLINE(*const-cast*)
      const_cast<void*>(src),
      1,
      &size,
      &stride,
      0,
      aoti_torch_dtype_uint8(),
      src_device_type,
      src_device_index,
      &src_handle));
  RAIIAtenTensorHandle src_tensor(src_handle);
  AOTI_TORCH_ERROR_CODE_CHECK(
      aoti_torch_copy_(dst_handle, src_handle, /*non_blocking=*/0));
}
#endif // AOTI_USE_PRIVATEUSE1
} // anonymous namespace

namespace torch::aot_inductor {

inline std::atomic<int>& pinnedAsyncConstantsCopySetting() {
  // -1: use env fallback, 0: disabled, 1: enabled.
  static std::atomic<int> setting{-1};
  return setting;
}

inline void setUsePinnedAsyncConstantsCopy(bool enabled) {
  pinnedAsyncConstantsCopySetting().store(
      enabled ? 1 : 0, std::memory_order_relaxed);
}

inline bool usePinnedAsyncConstantsCopy() {
  const int setting =
      pinnedAsyncConstantsCopySetting().load(std::memory_order_relaxed);
  if (setting != -1) {
    return setting == 1;
  }
#ifdef USE_CUDA
  // Only the env var is latched; setUsePinnedAsyncConstantsCopy() is checked
  // above on every call and overrides it, including the ROCm default.
  static const bool enabled_from_env = [] {
    const char* env = std::getenv("AOTI_COPY_USE_PINNED_ASYNC");
#ifdef USE_ROCM
    // On by default on ROCm, where an unset or empty value counts as unset. A
    // large pageable copy out of the .so's read-only constant pages makes ROCm
    // try to pin those pages; on MI300X the pinning fails thousands of times
    // per container and creating a container took 40-50 s instead of 0.5 s
    // with the staged copy. AOTI_COPY_USE_PINNED_ASYNC=0 turns it off.
    if (env == nullptr || env[0] == '\0') {
      return true;
    }
#endif
    return envFlagIsEnabled(env);
  }();
  return enabled_from_env;
#else
  return false;
#endif
}

inline std::atomic<size_t>& pinnedAsyncConstantsCopyStageBufferBytesSetting() {
  // 0: use env/default fallback. Nonzero values are bytes per staging buffer.
  static std::atomic<size_t> bytes{0};
  return bytes;
}

inline void setPinnedAsyncConstantsCopyStageBufferBytes(size_t bytes) {
  pinnedAsyncConstantsCopyStageBufferBytesSetting().store(
      bytes, std::memory_order_relaxed);
}

inline size_t pinnedAsyncConstantsCopyStageBufferBytes() {
  return pinnedAsyncConstantsCopyStageBufferBytesSetting().load(
      std::memory_order_relaxed);
}

inline std::atomic<size_t>& pinnedAsyncConstantsCopyCpuThreadsSetting() {
  // 0: use env/default fallback. Nonzero values are total CPU copy threads.
  static std::atomic<size_t> threads{0};
  return threads;
}

inline void setPinnedAsyncConstantsCopyCpuThreads(size_t threads) {
  pinnedAsyncConstantsCopyCpuThreadsSetting().store(
      threads, std::memory_order_relaxed);
}

inline size_t pinnedAsyncConstantsCopyCpuThreads() {
  return pinnedAsyncConstantsCopyCpuThreadsSetting().load(
      std::memory_order_relaxed);
}

using ConstantMap = std::unordered_map<std::string, RAIIAtenTensorHandle>;

// valid device strs are: cpu, cuda, cuda:0, cuda:1, ..., plus the name the
// PrivateUse1 backend registered at runtime (e.g. npu, npu:0).
// Update the list here if more in-tree devices are supported in the future
inline void parse_device_str(
    const std::string& device_str,
    int32_t& device_type,
    int32_t& device_idx) {
  // In-tree devices match (cpu|cuda|xpu|mps|mtia)(:[0-9]+)?.
  const std::string_view str(device_str);
  const size_t colon = str.find(':');
  const std::string_view name = str.substr(0, colon);
  bool matched = name == "cpu" || name == "cuda" || name == "xpu" ||
      name == "mps" || name == "mtia";
  int64_t index = -1;
  if (matched && colon != std::string_view::npos) {
    const std::string_view digits = str.substr(colon + 1);
    matched = !digits.empty();
    index = 0;
    for (const char c : digits) {
      if (c < '0' || c > '9') {
        matched = false;
        break;
      }
      index = index * 10 + (c - '0');
      if (index > std::numeric_limits<int32_t>::max()) {
        matched = false;
        break;
      }
    }
  }
#ifdef AOTI_USE_PRIVATEUSE1
  if (!matched) {
    // c10::Device knows the registered PrivateUse1 name and validates the index
    uint32_t parsed_type = 0;
    const char* str = device_str.c_str();
    auto err = torch_parse_device_string(str, &parsed_type, &device_idx);
    const uint32_t pu1 = aoti_torch_device_type_privateuse1();
    AOTI_RUNTIME_CHECK(
        err == AOTI_TORCH_SUCCESS && parsed_type == pu1,
        "Invalid device: " + device_str);
    device_type = aoti_torch_device_type_privateuse1();
    return;
  }
#endif
  AOTI_RUNTIME_CHECK(matched, "Invalid device: " + device_str);

  if (name == "cpu") {
    device_type = aoti_torch_device_type_cpu();
  } else if (name == "cuda") {
    device_type = aoti_torch_device_type_cuda();
#ifdef USE_XPU
  } else if (name == "xpu") {
    device_type = aoti_torch_device_type_xpu();
#endif
#ifdef USE_MPS
  } else if (name == "mps") {
    device_type = aoti_torch_device_type_mps();
#endif
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0 && defined(USE_MTIA)
  } else if (name == "mtia") {
    device_type = aoti_torch_device_type_mtia();
#endif
  } else {
    AOTI_RUNTIME_CHECK(false, "Invalid device: " + device_str);
  }
  device_idx = static_cast<int32_t>(index);
}

#ifdef USE_CUDA
struct AOTICudaMemcpyThrottleConfig {
  size_t chunk_size;
  int sleep_us;

  static const AOTICudaMemcpyThrottleConfig& get() {
    static AOTICudaMemcpyThrottleConfig instance = read_from_env();
    return instance;
  }

 private:
  static AOTICudaMemcpyThrottleConfig read_from_env() {
    AOTICudaMemcpyThrottleConfig cfg{};
    const char* chunk_env = std::getenv("AOTI_CUDA_COPY_CHUNK_SIZE");
    const char* sleep_env = std::getenv("AOTI_CUDA_COPY_SLEEP_US");
    try {
      cfg.chunk_size = chunk_env ? std::stoull(chunk_env) : 0;
    } catch (...) {
      cfg.chunk_size = 0;
    }
    try {
      cfg.sleep_us = sleep_env ? std::stoi(sleep_env) : 0;
    } catch (...) {
      cfg.sleep_us = 0;
    }
    return cfg;
  }
};

inline void aoti_cuda_memcpy_throttled(
    void* dst,
    const void* src,
    size_t size,
    cudaMemcpyKind kind) {
  const auto& cfg = AOTICudaMemcpyThrottleConfig::get();
  if (cfg.chunk_size == 0 || cfg.chunk_size >= size) {
    AOTI_RUNTIME_CUDA_CHECK(cudaMemcpy(dst, src, size, kind));
    return;
  }
  auto* dst_bytes = static_cast<uint8_t*>(dst);
  auto* src_bytes = static_cast<const uint8_t*>(src);
  for (size_t off = 0; off < size; off += cfg.chunk_size) {
    size_t copy_size = std::min(cfg.chunk_size, size - off);
    AOTI_RUNTIME_CUDA_CHECK(
        cudaMemcpy(dst_bytes + off, src_bytes + off, copy_size, kind));
    if (cfg.sleep_us > 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(cfg.sleep_us));
    }
  }
}
#endif

// Defines the base class for AOTInductorModel, which is generated by the
// AOTInductor cpp codegen. Since we do not need dynamic dispatch, we rely
// on curiously recurring template pattern (CRTP) to save some runtime
// v-table overhead. The generated AOTInductorModel is specialized with
// methods such as run_impl.
template <typename Model>
class AOTInductorModelBase {
 public:
  AOTInductorModelBase(
      size_t num_inputs,
      size_t num_outputs,
      size_t num_constants,
      const std::string& device_str,
      std::optional<std::string> cubin_dir,
      bool include_weights = true)
      : inputs_info_(num_inputs),
        outputs_info_(num_outputs),
        constants_info_(num_constants),
        cubin_dir_(std::move(cubin_dir)),
        include_weights(include_weights) {
#if defined(_WIN32) && defined(_OPENMP) && defined(_MSC_VER) && \
    !defined(__clang__) && !defined(_OPENMP_LLVM_RUNTIME)
    // MSVC's omp.h declares this function dllimport, so its address belongs to
    // the runtime rather than an import thunk in the model DLL.
    // Keep the runtime alive for its workers without retaining model DLLs.
    HMODULE openmp_runtime = nullptr;
    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                GET_MODULE_HANDLE_EX_FLAG_PIN,
            reinterpret_cast<LPCWSTR>(&omp_get_max_threads),
            &openmp_runtime)) {
      const auto error = GetLastError();
      AOTI_RUNTIME_CHECK(
          false,
          "Failed to retain the OpenMP runtime: " + std::to_string(error));
    }
#endif
    parse_device_str(device_str, device_type_, device_idx_);

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0 && defined(USE_MTIA)
    if (device_type_ == aoti_torch_device_type_mtia()) {
      if (device_idx_ == -1) {
        AOTI_TORCH_ERROR_CODE_CHECK(
            aoti_torch_get_current_device_index(&device_idx_));
      }
    }
#endif

#ifdef AOTI_USE_PRIVATEUSE1
    if (device_type_ == aoti_torch_device_type_privateuse1()) {
      if (device_idx_ == -1) {
        AOTI_TORCH_ERROR_CODE_CHECK(
            aoti_torch_get_current_device_index(&device_idx_));
      }
    }
#endif

#ifdef USE_CUDA
    if (device_idx_ == -1) {
      AOTI_RUNTIME_CUDA_CHECK(cudaGetDevice(&device_idx_));
    } else {
      // If device_idx_ is passed in, we need to set the current device to it
      AOTI_RUNTIME_CUDA_CHECK(cudaSetDevice(device_idx_));
    }
#endif // USE_CUDA
#ifdef USE_XPU
    if (device_idx_ == -1) {
      aoti_torch_get_current_xpu_device(&device_idx_);
    } else {
      aoti_torch_set_current_xpu_device(device_idx_);
    }
#endif // USE_XPU
#ifdef USE_MPS
    if (device_idx_ == -1) {
      device_idx_ = 0;
    }
#endif // USE_MPS
  }

  // NOLINTNEXTLINE(modernize-use-equals-default)
  ~AOTInductorModelBase() {
#ifdef USE_MMAP_SELF
    if (self_mmap) {
      if (munmap(self_mmap, self_mmap_size) != 0) {
        std::cerr << "Failed to unmap AOTInductor model constants: "
                  << std::strerror(errno) << '\n';
      }
    }
#endif // USE_MMAP_SELF
#ifdef USE_CUDA
    if (run_finished_) {
      auto code = cudaEventDestroy(*run_finished_);
      if (code != cudaSuccess) {
        std::cerr << "Failed to destroy CUDA event in AOTInductor model: "
                  << cudaGetErrorString(code) << '\n';
      }
    }
#endif // USE_CUDA
#ifdef USE_XPU
    if (run_finished_) {
      (*run_finished_)->wait_and_throw();
      delete *run_finished_;
    }
#endif // USE_XPU
  }

  AOTInductorModelBase(AOTInductorModelBase&&) = delete;
  AOTInductorModelBase& operator=(AOTInductorModelBase&&) = delete;
  AOTInductorModelBase(const AOTInductorModelBase&) = delete;
  AOTInductorModelBase& operator=(const AOTInductorModelBase&) = delete;

  void run(
      AtenTensorHandle*
          input_handles, // array of input AtenTensorHandle; handles
                         // are stolen; the array itself is borrowed
      AtenTensorHandle*
          output_handles, // array for writing output AtenTensorHandle; handles
                          // will be stolen by the caller; the array itself is
                          // borrowed
      DeviceStreamType stream,
      AOTIProxyExecutorHandle proxy_executor) {
#ifdef USE_CUDA
    bind_device_context();
    if (!run_finished_) {
      cudaEvent_t run_finished = nullptr;
      AOTI_RUNTIME_CUDA_CHECK(cudaEventCreate(&run_finished));
      run_finished_.emplace(run_finished);
    }
#elif defined(USE_XPU)
    if (run_finished_) {
      (*run_finished_)->wait_and_throw();
      delete *run_finished_;
      run_finished_.reset();
    }
    if (stream == nullptr) {
      aoti_torch_get_current_xpu_stream(this->device_idx_, (void**)&stream);
    }
#else // !USE_CUDA && !USE_XPU
    run_finished_ = false;
#endif

    auto* model = static_cast<Model*>(this);
    model->run_impl(input_handles, output_handles, stream, proxy_executor);

#ifdef USE_CUDA
    AOTI_RUNTIME_CUDA_CHECK(cudaEventRecord(*run_finished_, stream));
#elif defined(USE_XPU)
    run_finished_ = std::make_optional<sycl::event*>(new sycl::event(
        static_cast<sycl::queue*>(stream)->ext_oneapi_submit_barrier()));
#else // !USE_CUDA && !USE_XPU
#ifdef AOTI_USE_PRIVATEUSE1
    // The C ABI has no portable event, so block until the device is idle for
    // run_finished_ to be accurate.
    if (device_type_ == aoti_torch_device_type_privateuse1()) {
      AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_synchronize_device(device_idx_));
    }
#endif
    run_finished_ = true;
#endif // USE_CUDA
  }

  // Non-thread-aware variant of run(). Obviously unsafe to use in a threaded
  // environment :)
  void run_single_threaded(
      AtenTensorHandle*
          input_handles, // array of input AtenTensorHandle; handles
                         // are stolen; the array itself is borrowed
      AtenTensorHandle*
          output_handles, // array for writing output AtenTensorHandle; handles
                          // will be stolen by the caller; the array itself is
                          // borrowed
      DeviceStreamType stream,
      AOTIProxyExecutorHandle proxy_executor) {
    // don't bother with any of the run_finished stuff; this is unsafe to call
    // in a threaded context
#ifdef USE_CUDA
    bind_device_context();
#endif // USE_CUDA
    auto* model = static_cast<Model*>(this);
    model->run_impl(input_handles, output_handles, stream, proxy_executor);
  }

#ifdef USE_CUDA
  // Like run(), but runs the model as CUDA graphs through this instance's
  // CudaGraphManager. max_graphs only applies when the manager is created, on
  // the first call. Static-linkage callers get none of the container's
  // checks: the graphs keep reading the constants they were captured with, so
  // don't change or free them after a capture.
  void run_with_lazy_cuda_graphs(
      AtenTensorHandle*
          input_handles, // array of input AtenTensorHandle; handles
                         // are stolen; the array itself is borrowed
      AtenTensorHandle*
          output_handles, // array for writing output AtenTensorHandle; handles
                          // will be stolen by the caller; the array itself is
                          // borrowed
      DeviceStreamType stream,
      AOTIProxyExecutorHandle proxy_executor,
      std::optional<int64_t> max_graphs) {
    auto& manager = cuda_graph_manager(max_graphs, /*static_inputs=*/false);
    auto inputs =
        steal_from_raw_handles_to_raii_handles(input_handles, num_inputs());
    auto borrowed_inputs = borrow_cuda_graph_inputs(inputs);
    manager.run(
        cuda_graph_region(proxy_executor),
        borrowed_inputs.data(),
        borrowed_inputs.size(),
        output_handles,
        num_outputs(),
        stream);
    AOTI_RUNTIME_CUDA_CHECK(cudaEventRecord(*run_finished_, stream));
  }

  // Runs the model once eagerly, then captures on the caller's inputs.
  void capture_cuda_graphs_with_static_inputs(
      AtenTensorHandle* input_handles,
      DeviceStreamType stream,
      AOTIProxyExecutorHandle proxy_executor) {
    auto& manager = cuda_graph_manager(std::nullopt, /*static_inputs=*/true);
    auto inputs =
        steal_from_raw_handles_to_raii_handles(input_handles, num_inputs());
    auto borrowed_inputs = borrow_cuda_graph_inputs(inputs);
    manager.capture_static(
        cuda_graph_region(proxy_executor),
        borrowed_inputs.data(),
        borrowed_inputs.size(),
        num_outputs(),
        stream);
    AOTI_RUNTIME_CUDA_CHECK(cudaEventRecord(*run_finished_, stream));
  }

  // Static-inputs mode: replays the CUDA graph captured on the inputs; see
  // AOTInductorModelContainerRunWithCudaGraphsOnInstanceBorrowedOutputs.
  void run_with_static_input_cuda_graphs(
      AtenTensorHandle* input_handles, // array of input AtenTensorHandle;
                                       // handles are stolen; the array itself
                                       // is borrowed
      AtenTensorHandle* output_handles, // array for writing output
                                        // AtenTensorHandle; handles will be
                                        // stolen by the caller; the array
                                        // itself is borrowed
      DeviceStreamType stream) {
    auto& manager = cuda_graph_manager(std::nullopt, /*static_inputs=*/true);
    auto inputs =
        steal_from_raw_handles_to_raii_handles(input_handles, num_inputs());
    auto borrowed_inputs = borrow_cuda_graph_inputs(inputs);
    manager.replay_static(
        borrowed_inputs.data(),
        borrowed_inputs.size(),
        output_handles,
        num_outputs(),
        stream);
    AOTI_RUNTIME_CUDA_CHECK(cudaEventRecord(*run_finished_, stream));
  }

  bool has_cuda_graphs() {
    return cudagraph_manager_ && cudagraph_manager_->num_graphs() > 0;
  }

#endif // USE_CUDA

  std::unordered_map<std::string, AtenTensorHandle> run_const_fold(
      DeviceStreamType stream,
      AOTIProxyExecutorHandle proxy_executor,
      bool initialization = false) {
#ifdef USE_CUDA
    bind_device_context();
    if (!run_finished_) {
      cudaEvent_t run_finished = nullptr;
      AOTI_RUNTIME_CUDA_CHECK(cudaEventCreate(&run_finished));
      run_finished_.emplace(run_finished);
    }
#elif defined(USE_XPU)
    if (run_finished_) {
      (*run_finished_)->wait_and_throw();
      delete *run_finished_;
      run_finished_.reset();
    }
    if (stream == nullptr) {
      aoti_torch_get_current_xpu_stream(this->device_idx_, (void**)&stream);
    }
#else // !USE_CUDA && !USE_XPU
    run_finished_ = false;
#endif

    auto* model = static_cast<Model*>(this);
    auto folded_constants =
        model->const_run_impl(stream, proxy_executor, initialization);

    // const_run_impl returns owning raw AtenTensorHandles in the map. The
    // fallible calls below (cudaEventRecord / XPU barrier /
    // wait_for_completion) can throw; without cleanup the map's destructor
    // drops those raw handles without freeing the underlying tensors, leaking
    // folded-constant GPU memory (the container catches and keeps serving, so
    // it accumulates). Free the still-owned handles on the error path only.
    // This header is compiled into model.so, so use only the stable C ABI (no
    // c10 scope-guard).
    try {
#ifdef USE_CUDA
      AOTI_RUNTIME_CUDA_CHECK(cudaEventRecord(*run_finished_, stream));
#elif defined(USE_XPU)
      run_finished_ = std::make_optional<sycl::event*>(new sycl::event(
          static_cast<sycl::queue*>(stream)->ext_oneapi_submit_barrier()));

#else // !USE_CUDA && !USE_XPU
#ifdef AOTI_USE_PRIVATEUSE1
      if (device_type_ == aoti_torch_device_type_privateuse1()) {
        AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_synchronize_device(device_idx_));
      }
#endif
      run_finished_ = true;
#endif // USE_CUDA

      // Wait for the constant folding kernels to complete. The folded
      // constants may be read by inference on a different stream after
      // swap_constant_buffer(), which has no GPU synchronization.
      wait_for_completion();
    } catch (...) {
      for (auto& kv : folded_constants) {
        if (kv.second != nullptr) {
          (void)aoti_torch_delete_tensor_object(kv.second);
          kv.second = nullptr;
        }
      }
      throw;
    }

    return folded_constants;
  }

  void update_constants_from_blob(const uint8_t* weight_blob_ptr) {
#if defined(USE_MMAP_EXTERNAL)
    user_managed_mmap = const_cast<uint8_t*>(weight_blob_ptr);
    load_constants(true);
#endif
  }

  void load_constants(bool force = false) {
    did_call_load_constants_ = true;
    size_t num_constants = this->num_constants();
    size_t num_folded_constants = this->num_folded_constants();
    constants_map_->reserve(num_constants);

    // A CUDA model can still have constants on CPU,
    // so we need a separate secondary blob for them.
    std::vector<size_t> constants_internal_offset(
        num_constants - num_folded_constants);
    std::vector<size_t> aux_cpu_constants_internal_offset(
        num_constants - num_folded_constants);
    size_t blob_size = 0;
    size_t aux_cpu_blob_size = 0;
    compute_constant_blob(
        blob_size,
        constants_internal_offset,
        aux_cpu_blob_size,
        aux_cpu_constants_internal_offset);

    if (!force && !include_weights) {
      return;
    }

    // Allocate main blob
    if (blob_size > 0) {
#if defined(USE_CUDA) || defined(USE_XPU) || defined(USE_MPS)
      constant_blob_ = RAII_gpuMalloc(blob_size);
#elif TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0 && defined(USE_MTIA)
      constant_blob_ = RAII_mtiaMalloc(blob_size, device_idx_);
#elif defined(AOTI_USE_PRIVATEUSE1)
      constant_blob_ = RAII_privateuse1Malloc(blob_size, device_idx_);
#else
      constant_blob_ = RAII_cpuMalloc(blob_size);
#endif
    }

    // Allocate secondary blob on CPU
    if (aux_cpu_blob_size > 0) {
      aux_cpu_constant_blob_ = RAII_cpuMalloc(aux_cpu_blob_size);
    }

    size_t bytes_read = 0;
    size_t main_blob_idx = 0;
    size_t aux_cpu_blob_idx = 0;

#ifdef USE_CUDA
    // Pinned async staging pool for the constant H2D copies below (see
    // usePinnedAsyncConstantsCopy()). nullptr (disabled, nothing to copy, or
    // allocation failure) keeps the throttled synchronous path.
    bool use_copy_tasks = !force && include_weights && blob_size > 0;
    if (use_copy_tasks) {
      for (size_t i = 0; i < num_constants; ++i) {
        if (!this->constant_from_folded(i) &&
            this->constant_device_type(i) != device_type_) {
          use_copy_tasks = false;
          break;
        }
      }
    }
    auto staging_pool = blob_size > 0
        ? tryMakeConstantsStagingPool(use_copy_tasks)
        : std::unique_ptr<PinnedStagingPool>();
    PinnedStagingPool* pool_raw = staging_pool.get();
#endif

    auto _copy_start = std::chrono::steady_clock::now();
    AOTI_LOG_LOADING(
        "load_constants: starting H2D copy of " << num_constants
                                                << " constants");

    for (size_t i = 0; i < num_constants; i++) {
      bool from_folded = this->constant_from_folded(i);
      if (from_folded) {
        continue;
      }
      std::string name = this->constant_name(i);
      size_t data_size = this->constant_data_size(i);
      int32_t const_device_type = this->constant_device_type(i);
      bool device_type_matches = const_device_type == device_type_;

      // Mixed-device constants are only supported when the secondary device is
      // CPU. If a constant was compiled for a non-CPU device but we're loading
      // on a different device, we cannot safely create the tensor.
      AOTI_RUNTIME_CHECK(
          device_type_matches ||
              const_device_type == aoti_torch_device_type_cpu(),
          "Mixed-device constants are only supported when the secondary "
          "device is CPU. Constant '" +
              name +
              "' was compiled for a non-CPU device. "
              "Hint: This can happen if you compiled on GPU but are loading "
              "on CPU, which is not supported. In AOTI, you must compile and "
              "load on the same device type.");

      uint8_t* internal_ptr = nullptr;
      if (data_size != 0) {
        if (device_type_matches) {
          internal_ptr = constant_ptr(
              constants_internal_offset[main_blob_idx],
              bytes_read,
              data_size,
              /* skip_copy = */ false
#ifdef USE_CUDA
              ,
              pool_raw
#endif
          );
        } else {
          auto* aux_cpu_constants_ptr =
              static_cast<uint8_t*>(aux_cpu_constant_blob_.get());
          internal_ptr = aux_cpu_constants_ptr +
              aux_cpu_constants_internal_offset[aux_cpu_blob_idx];
          memcpy(internal_ptr, _get_constants_start() + bytes_read, data_size);
        }
      }

      // Always increment blob indices to stay in sync with
      // compute_constant_blob(), even for zero-size constants.
      if (device_type_matches) {
        main_blob_idx++;
      } else {
        aux_cpu_blob_idx++;
      }

      bytes_read += data_size;

      // Create at::Tensor from copied memory.
      auto dtype = this->constant_dtype(i);
      auto ndim = this->constant_ndim(i);
      auto size = this->constant_shape(i);
      auto stride = this->constant_stride(i);
#ifdef USE_MPS
      auto offset = this->constant_offset(i) +
          (constants_internal_offset[i] / aoti_torch_dtype_element_size(dtype));
#else
      auto offset = this->constant_offset(i);
#endif
      auto layout = this->constant_layout(i);
      auto opaque_metadata_ptr = this->opaque_metadata(i);
      auto opaque_metadata_size = this->opaque_metadata_size(i);

      AtenTensorHandle tensor_handle = nullptr;
      AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_create_tensor_from_blob_v2(
          internal_ptr,
          ndim,
          size,
          stride,
          offset,
          dtype,
          const_device_type,
          device_type_matches ? device_idx_ : 0,
          &tensor_handle,
          layout,
          opaque_metadata_ptr,
          opaque_metadata_size));
      constants_map_->emplace(std::move(name), tensor_handle);
    }
#ifdef USE_CUDA
    // Synchronize the staging stream (surfacing any async copy error) and
    // release the pinned buffers before the loaded constants are observed by
    // callers.
    if (staging_pool != nullptr) {
      staging_pool->finish();
    }
    staging_pool.reset();
#endif
    auto _copy_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - _copy_start)
                        .count();
    AOTI_LOG_LOADING(
        "load_constants: H2D copy completed in " << _copy_ms << " ms");
    if (constants_map_) {
      this->update_constants_array_from_map();
    }
  }

  void set_constant_blob_releasable(bool releasable) {
    constant_blob_releasable_ = releasable;
  }

  RAIIDataPtr release_constant_blob() {
    if (!constant_blob_releasable_) {
      return RAIIDataPtr{};
    }
    return std::move(constant_blob_);
  }

  RAIIDataPtr release_aux_cpu_constant_blob() {
    if (!constant_blob_releasable_) {
      return RAIIDataPtr{};
    }
    return std::move(aux_cpu_constant_blob_);
  }

  std::shared_ptr<std::vector<ConstantHandle>> get_constants_array() {
    return constants_;
  }

  int32_t get_device_type() const {
    return device_type_;
  }

  int32_t get_device_idx() const {
    return device_idx_;
  }

  uint8_t* constant_ptr(
      size_t constant_offset,
      size_t bytes_read,
      size_t data_size,
      bool skip_copy
#ifdef USE_CUDA
      ,
      PinnedStagingPool* staging_pool = nullptr
#endif
  ) {
    auto* constants_ptr = static_cast<uint8_t*>(constant_blob_.get());
    uint8_t* internal_ptr = constants_ptr + constant_offset;
    // TODO: Handle shared storage case.
    if (!skip_copy) {
#ifdef USE_XPU
      sycl::queue* queue_ptr = nullptr;
      aoti_torch_get_current_sycl_queue((void**)&queue_ptr);
      queue_ptr
          ->memcpy(internal_ptr, _get_constants_start() + bytes_read, data_size)
          .wait();
#elif USE_CUDA
      // Prefer the pinned async staging path when the caller supplied a pool
      // (see usePinnedAsyncConstantsCopy()). Otherwise fall back to the
      // throttled synchronous copy.
      if (staging_pool != nullptr) {
        staging_pool->copyH2DViaStage(
            internal_ptr, _get_constants_start() + bytes_read, data_size);
      } else {
        aoti_cuda_memcpy_throttled(
            internal_ptr,
            _get_constants_start() + bytes_read,
            data_size,
            cudaMemcpyHostToDevice);
      }
#elif USE_MPS
      aoti_torch_mps_memcpy(
          constants_ptr,
          constant_offset,
          bytes_read,
          data_size,
          _get_constants_start());
      return constants_ptr;
#elif TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0 && defined(USE_MTIA)
      mtia_memcpy_h2d(
          internal_ptr,
          _get_constants_start() + bytes_read,
          data_size,
          device_idx_);
#elif defined(AOTI_USE_PRIVATEUSE1)
      privateuse1_memcpy(
          internal_ptr,
          _get_constants_start() + bytes_read,
          data_size,
          device_idx_);
#else
      memcpy(internal_ptr, _get_constants_start() + bytes_read, data_size);
#endif
    }
    return internal_ptr;
  }

  void compute_constant_blob(
      size_t& blob_size,
      std::vector<size_t>& constants_internal_offset,
      size_t& aux_cpu_blob_size,
      std::vector<size_t>& aux_cpu_constants_internal_offset) {
    size_t num_constants = this->num_constants();
    blob_size = 0;
    aux_cpu_blob_size = 0;
    size_t main_idx = 0;
    size_t aux_idx = 0;

    for (size_t i = 0; i < num_constants; i++) {
      if (this->constant_from_folded(i)) {
        continue;
      }

      size_t data_size = this->constant_data_size(i);
      // ok to use same AOTI_CONST_ALIGNMENT for both main and auxiliary blobs
      if (data_size % AOTI_CONST_ALIGNMENT) {
        data_size = AOTI_CONST_ALIGNMENT +
            (data_size / AOTI_CONST_ALIGNMENT) * AOTI_CONST_ALIGNMENT;
      }

      if (this->constant_device_type(i) == device_type_) {
        constants_internal_offset[main_idx++] = blob_size;
        blob_size += data_size;
      } else {
        aux_cpu_constants_internal_offset[aux_idx++] = aux_cpu_blob_size;
        aux_cpu_blob_size += data_size;
      }
    }
  }

  size_t num_inputs() const {
    return inputs_info_.size();
  }

  size_t num_outputs() const {
    return outputs_info_.size();
  }

  size_t num_constants() const {
    return constants_info_.size();
  }

  size_t num_folded_constants() const {
    size_t total_consts = this->num_constants();
    size_t folded_consts = 0;
    for (size_t i = 0; i < total_consts; i++) {
      if (this->constant_from_folded(i)) {
        folded_consts++;
      }
    }
    return folded_consts;
  }

  const char* input_name(int64_t idx) const {
    return inputs_info_.at(idx).name;
  }

  const char* output_name(int64_t idx) const {
    return outputs_info_.at(idx).name;
  }

  const char* constant_name(int64_t idx) const {
    return constants_info_.at(idx).name;
  }

  size_t constant_ndim(int64_t idx) {
    return constants_info_.at(idx).shape.size();
  }

  const int64_t* constant_shape(int64_t idx) const {
    return constants_info_.at(idx).shape.data();
  }

  const int64_t* constant_stride(int64_t idx) const {
    return constants_info_.at(idx).stride.data();
  }

  int32_t constant_dtype(int64_t idx) const {
    return constants_info_.at(idx).dtype;
  }

  int32_t constant_layout(int64_t idx) const {
    return constants_info_.at(idx).layout;
  }

  size_t constant_offset(int64_t idx) const {
    return constants_info_.at(idx).offset;
  }

  size_t constant_data_size(int64_t idx) const {
    return constants_info_.at(idx).data_size;
  }

  const char* constant_original_fqn(int64_t idx) const {
    return constants_info_.at(idx).original_fqn;
  }

  const uint8_t* opaque_metadata(int64_t idx) const {
    return constants_info_.at(idx).opaque_metadata.data();
  }

  size_t opaque_metadata_size(int64_t idx) {
    return constants_info_.at(idx).opaque_metadata.size();
  }

  bool constant_from_folded(int64_t idx) const {
    return constants_info_.at(idx).from_folded;
  }

  int32_t constant_type(int64_t idx) const {
    return constants_info_.at(idx).type;
  }

  int32_t constant_device_type(int64_t idx) const {
    return constants_info_.at(idx).device_type;
  }

  const char* get_in_spec() const {
    return in_spec_.c_str();
  }

  const char* get_out_spec() const {
    return out_spec_.c_str();
  }

  uint64_t constant_blob_size() const {
#if defined(USE_MMAP_SELF) || defined(USE_MMAP_EXTERNAL)
    const uint64_t weights_size =
        reinterpret_cast<const uint64_t*>(_binary_constants_bin_start)[0];
    return weights_size;
#else
    AOTI_RUNTIME_CHECK(
        false, "constant blob size is only available for mmap'd weights");
#endif
  }

  bool did_call_load_constants() const {
    return did_call_load_constants_;
  }

  void update_constants_array_from_map() {
    AOTI_RUNTIME_CHECK(
        constants_map_,
        "constants_map_ was not ready when constants_ is trying to be constructed from it!");
    if (!constants_) {
      constants_ =
          std::make_shared<std::vector<ConstantHandle>>(constants_info_.size());
    } else {
      constants_->resize(constants_info_.size());
    }
    int idx = 0;
    for (const auto& info : constants_info_) {
      const auto it = constants_map_->find(info.name);
      if (it != constants_map_->end()) {
        constants_->at(idx) = ConstantHandle(it->second);
      }
      idx++;
    }
  }

  void update_constants_map(
      std::shared_ptr<ConstantMap> constants_map,
      bool remap_constants_array = true) {
    constants_map_ = std::move(constants_map);
    if (remap_constants_array) {
      update_constants_array_from_map();
    }
  }

  // This function allows us to update the constants_ that is used to look up
  // the corresponding constant tensor during runtime.
  void update_constants_array(
      std::shared_ptr<std::vector<ConstantHandle>> constants_array) {
    constants_ = std::move(constants_array);
  }

  /// Returns true if the model is complete.
  bool is_finished() {
#ifdef USE_CUDA
    AOTI_RUNTIME_CHECK(run_finished_, "Model CUDA event was not initialized");

    auto event_status = cudaEventQuery(*run_finished_);
    if (event_status == cudaSuccess) {
      return true;
    } else if (event_status == cudaErrorNotReady) {
      return false;
    }

    AOTI_RUNTIME_CHECK(
        false,
        std::string("The model did not finish successfully. Error: ") +
            cudaGetErrorString(cudaGetLastError()));
#elif defined(USE_XPU)
    AOTI_RUNTIME_CHECK(run_finished_, "Model XPU event was not initialized");
    using namespace sycl::info;
    return (*run_finished_)->get_info<event::command_execution_status>() ==
        event_command_status::complete;

#else // !USE_CUDA && !USE_XPU
    return run_finished_;
#endif // USE_CUDA
  }

  /// Synchronizes completion event.
  void wait_for_completion() {
#ifdef USE_CUDA
    AOTI_RUNTIME_CHECK(run_finished_, "Model event was not initialized");

    AOTI_RUNTIME_CUDA_CHECK(cudaEventSynchronize(*run_finished_));
#endif // USE_CUDA
#ifdef USE_XPU
    AOTI_RUNTIME_CHECK(run_finished_, "Model event was not initialized");
    (*run_finished_)->wait_and_throw();
#endif
  }

 protected:
#ifdef USE_CUDA
  // Makes device_idx_'s primary context current on a calling thread that has
  // none, as before its first CUDA runtime call; cudaGetDevice() reports device
  // 0 there and binds nothing. Runtime calls bind the context lazily, but the
  // generated code's driver calls (cuModuleLoad when an instance first uses a
  // kernel, cuLaunchKernel on the default stream) fail with "invalid device
  // context". The stream guard in run_impl calls cudaSetDevice only when the
  // device changes, so on device_idx_ nothing else binds it. A context that is
  // already current, such as a green context, stays current, and the thread's
  // device does not change. HIP has no per-thread context to bind.
  void bind_device_context() const {
#ifndef USE_ROCM
    CUcontext context = nullptr;
    if (cuCtxGetCurrent(&context) == CUDA_SUCCESS && context != nullptr) {
      return;
    }
    int current_device = -1;
    AOTI_RUNTIME_CUDA_CHECK(cudaGetDevice(&current_device));
    if (current_device == device_idx_) {
      AOTI_RUNTIME_CUDA_CHECK(cudaSetDevice(device_idx_));
    }
#endif // USE_ROCM
  }
#endif // USE_CUDA
  uint8_t* _get_constants_start() {
#if defined(USE_MMAP_EXTERNAL)
    AOTI_RUNTIME_CHECK(
        user_managed_mmap,
        "Constants are not mmap'd. Use AOTInductorModelUpdateConstantsBlob to initialize the constants first.");
    // Mapped memory for weights
    return user_managed_mmap;
#endif

#ifndef USE_MMAP_SELF
    // NOLINTNEXTLINE(*const-cast*)
    return const_cast<uint8_t*>(_binary_constants_bin_start);
#else
    if (self_mmap) {
      return self_mmap;
    }
    Dl_info dl_info;
    // get pointer to constant which are appended to the binary
    AOTI_RUNTIME_CHECK(
        dladdr(__func__, &dl_info), "Can't find shared library name");
    int fd = open(dl_info.dli_fname, O_RDONLY);
    AOTI_RUNTIME_CHECK(fd >= 0, "Shared library file cannot be opened");
#ifdef _WIN32
    auto seek_result = _lseeki64(fd, 0, SEEK_END);
#else
    auto seek_result = lseek(fd, 0, SEEK_END);
#endif
    AOTI_RUNTIME_CHECK(
        seek_result >= 0, "Failed to seek to end of shared library file");
    auto weights_size =
        reinterpret_cast<const uint64_t*>(_binary_constants_bin_start)[0];
    auto magic_number =
        reinterpret_cast<const uint64_t*>(_binary_constants_bin_start)[1];
    uint64_t fsize = static_cast<uint64_t>(seek_result);
    AOTI_RUNTIME_CHECK(
        fsize >= weights_size,
        "Shared library file is smaller than embedded weights size");
    auto weights_offset = fsize - weights_size;
    AOTI_RUNTIME_CHECK(
        (weights_offset & 0x3fff) == 0,
        "weights_offset must be aligned to 16K boundary");
    auto ptr = mmap(
        NULL,
        weights_size,
        PROT_READ | PROT_WRITE,
        MAP_PRIVATE,
        fd,
        weights_offset);
    close(fd);
    AOTI_RUNTIME_CHECK(ptr != MAP_FAILED, "mmap() failed");
    self_mmap = static_cast<uint8_t*>(ptr);
    self_mmap_size = static_cast<size_t>(weights_size);
    AOTI_RUNTIME_CHECK(
        reinterpret_cast<uint64_t*>(
            self_mmap + weights_size - sizeof(uint64_t))[0] == magic_number,
        "Weights data seems corrupt");
    return self_mmap;
#endif
  }

  struct ParamInfo {
    const char* name = nullptr;
  };

  struct ConstInfo {
    const char* name = nullptr;
    std::vector<int64_t> shape;
    std::vector<int64_t> stride;
    int32_t dtype{};
    int32_t device_type{};
    int64_t offset{};
    size_t data_size{};
    int32_t layout{};
    std::vector<uint8_t> opaque_metadata;
    int64_t opaque_metadata_size{};
    const char* original_fqn = nullptr;
    bool from_folded{};
    int32_t type{};
  };

  std::vector<ParamInfo> inputs_info_;
  std::vector<ParamInfo> outputs_info_;
  std::vector<ConstInfo> constants_info_;
  std::string in_spec_;
  std::string out_spec_;

  std::shared_ptr<ConstantMap> constants_map_;
  std::shared_ptr<std::vector<ConstantHandle>> constants_;

  // Holds the blob storage for constants' at::Tensor.
  RAIIDataPtr constant_blob_;
  // For mixed-device models, aux_cpu_constant_blob_ holds CPU constants
  RAIIDataPtr aux_cpu_constant_blob_;

#if defined(USE_MMAP_SELF)
  // Mapped memory for weights
  uint8_t* self_mmap = NULL;
  // Length passed to mmap, so the destructor unmaps exactly what was mapped.
  size_t self_mmap_size = 0;
#endif

#if defined(USE_MMAP_EXTERNAL)
  // Mapped memory for weights
  uint8_t* user_managed_mmap = NULL;
#endif

  // A directory with CUDA binary files, e.g. compiled kernels, etc.
  const std::optional<std::string> cubin_dir_;

  // This is the flag that implies whether the weight is included in the model.
  // If True, we would prepare the weight when loading the model, otherwise the
  // model will be loaded without weights, and need to be provided by the user.
  bool include_weights;
  bool did_call_load_constants_{false};
  // External-constants containers borrow tensor handles from the caller; their
  // release_* calls intentionally return empty handles.
  bool constant_blob_releasable_{true};

  // Record if the model finishes an inference run so that its owning
  // AOTModelContainer can reuse this instance.
#ifdef USE_CUDA
  std::optional<cudaEvent_t> run_finished_;
#elif defined(USE_XPU)
  std::optional<sycl::event*> run_finished_;
#else // !USE_CUDA
  bool run_finished_{};
#endif

  // Generated model uses this device index to create CUDA guards.
  int32_t device_type_{};
  int32_t device_idx_{};

  // Set by generated code compiled with aot_inductor.cudagraphs=True.
  bool cudagraphs_{false};
#ifdef USE_CUDA
  using CudaGraphManagerPtr =
      std::unique_ptr<CudaGraphManager, void (*)(CudaGraphManager*)>;
  CudaGraphManagerPtr cudagraph_manager_{nullptr, nullptr};

  CudaGraphManager& cuda_graph_manager(
      std::optional<int64_t> max_graphs,
      bool static_inputs) {
    AOTI_RUNTIME_CHECK(
        cudagraphs_,
        "Running as CUDA graphs requires compiling the model with "
        "aot_inductor.cudagraphs=True");
    bind_device_context();
    if (!run_finished_) {
      cudaEvent_t run_finished = nullptr;
      AOTI_RUNTIME_CUDA_CHECK(cudaEventCreate(&run_finished));
      run_finished_.emplace(run_finished);
    }
    if (cudagraph_manager_ &&
        cudagraph_manager_->static_inputs() != static_inputs) {
      AOTI_RUNTIME_CHECK(
          cudagraph_manager_->num_graphs() == 0,
          "The CUDA graph I/O mode can't change once graphs are captured");
      cudagraph_manager_.reset();
    }
    if (!cudagraph_manager_) {
      CudaGraphOptions options;
      if (max_graphs) {
        options.max_graphs = *max_graphs;
      }
      options.static_inputs = static_inputs;
      // Keep the CUDA graph shim references out of models compiled without
      // aot_inductor.cudagraphs.
      cudagraph_manager_ = CudaGraphManagerPtr(
          new CudaGraphManager(device_idx_, options),
          [](CudaGraphManager* manager) { delete manager; });
    }
    return *cudagraph_manager_;
  }

  static std::vector<AtenTensorHandle> borrow_cuda_graph_inputs(
      const std::vector<RAIIAtenTensorHandle>& inputs) {
    std::vector<AtenTensorHandle> borrowed;
    borrowed.reserve(inputs.size());
    for (const auto& input : inputs) {
      borrowed.push_back(input.get());
    }
    return borrowed;
  }

  auto cuda_graph_region(AOTIProxyExecutorHandle proxy_executor) {
    // run_impl steals the inputs the manager only lends, so it gets new
    // handles; it nulls each one it steals, so the rest are freed on error.
    return [this, proxy_executor](
               AtenTensorHandle* region_inputs,
               AtenTensorHandle* region_outputs,
               cudaStream_t region_stream) {
      std::vector<AtenTensorHandle> raw_inputs(num_inputs(), nullptr);
      try {
        for (size_t i = 0; i < raw_inputs.size(); ++i) {
          AOTI_TORCH_ERROR_CODE_CHECK(
              aoti_torch_new_tensor_handle(region_inputs[i], &raw_inputs[i]));
        }
        static_cast<Model*>(this)->run_impl(
            raw_inputs.data(), region_outputs, region_stream, proxy_executor);
      } catch (...) {
        for (auto handle : raw_inputs) {
          if (handle != nullptr) {
            aoti_torch_delete_tensor_object(handle);
          }
        }
        throw;
      }
    };
  }
#endif // USE_CUDA
};

// Codegen-ed classes can derive from this to keep pointers to loaded kernels.
class AOTInductorModelKernelsBase {
 public:
  AOTInductorModelKernelsBase() = default;
  AOTInductorModelKernelsBase(const AOTInductorModelKernelsBase&) = delete;
  AOTInductorModelKernelsBase(AOTInductorModelKernelsBase&&) noexcept = delete;
  AOTInductorModelKernelsBase& operator=(const AOTInductorModelKernelsBase&) =
      delete;
  AOTInductorModelKernelsBase& operator=(
      AOTInductorModelKernelsBase&&) noexcept = delete;
  // NOLINTNEXTLINE(modernize-use-equals-default)
  virtual ~AOTInductorModelKernelsBase() {
#ifdef USE_CUDA
    for (auto mod : loaded_modules_) {
      if (mod) {
        auto err = cuModuleUnload(mod);
        if (err != CUDA_SUCCESS) {
          const char* msg = nullptr;
          cuGetErrorString(err, &msg);
          std::cerr << "Failed to unload CUDA module in AOTInductor model: "
                    << (msg ? msg : "unknown error") << '\n';
        }
      }
    }
#endif // USE_CUDA
  }

#ifdef USE_CUDA
  // Tracks CUmodule handles loaded by loadKernel() so they can be
  // properly unloaded when the model is destroyed, preventing GPU
  // code object leaks.
  std::vector<CUmodule> loaded_modules_;
#endif // USE_CUDA
};

} // namespace torch::aot_inductor
