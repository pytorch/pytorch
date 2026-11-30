#include <c10/util/ScopeExit.h>
#include <c10/util/SmallVector.h>
#include <cupti.h>
#include <execinfo.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <sys/syscall.h>
#include <torch/csrc/profiler/unwind/unwind.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>

namespace py = pybind11;
namespace {
using Clock = std::chrono::steady_clock;
constexpr size_t kMaxFrames = 64;
constexpr size_t kBlockSize = 256;

struct Record {
  size_t api;
  uint64_t sequence;
  int64_t time_us, thread;
  std::optional<int64_t> duration_ns;
  CUresult result;
  uint32_t context_id, correlation_id;
  std::optional<uint32_t> context_device;
  std::optional<int> location_id;
  c10::SmallVector<std::pair<const char*, uint64_t>, 5> fields;
  std::vector<void*> stack;

  void field(const char* name, uint64_t value) {
    fields.emplace_back(name, value);
  }
  bool ok() const {
    return result == CUDA_SUCCESS;
  }
};

template <typename P>
void direct(Record& r, const P& p) {
  r.field("size", p.bytesize);
  if (r.ok())
    r.field("addr", *p.dptr);
}
template <typename P>
void async_alloc(Record& r, const P& p) {
  direct(r, p);
  r.field("stream", reinterpret_cast<uintptr_t>(p.hStream));
}
template <typename P>
void pool_alloc(Record& r, const P& p) {
  async_alloc(r, p);
  r.field("pool", reinterpret_cast<uintptr_t>(p.pool));
}
void managed(Record& r, const cuMemAllocManaged_params& p) {
  direct(r, p);
  r.field("flags", p.flags);
}
template <typename P>
void pitched(Record& r, const P& p) {
  r.field("width", p.WidthInBytes);
  r.field("height", p.Height);
  r.field("element_size", p.ElementSizeBytes);
  if (r.ok()) {
    r.field("addr", *p.dptr);
    r.field("pitch", *p.pPitch);
    r.field("size", uint64_t(*p.pPitch) * p.Height);
  }
}
template <typename P>
void free_addr(Record& r, const P& p) {
  r.field("addr", p.dptr);
}
template <typename P>
void free_async(Record& r, const P& p) {
  free_addr(r, p);
  r.field("stream", reinterpret_cast<uintptr_t>(p.hStream));
}
void create(Record& r, const cuMemCreate_params& p) {
  r.field("size", p.size);
  r.field("flags", p.flags);
  if (!r.ok())
    return;
  r.field("handle", *p.handle);
  const auto& prop = *p.prop;
  r.field("allocation_type", prop.type);
  r.field("handle_types", prop.requestedHandleTypes);
  r.field("location_type", prop.location.type);
  r.location_id = prop.location.id;
  if (prop.location.type == CU_MEM_LOCATION_TYPE_DEVICE)
    r.field("device", prop.location.id);
  r.field("compression_type", prop.allocFlags.compressionType);
  r.field("gpu_direct_rdma", prop.allocFlags.gpuDirectRDMACapable);
  r.field("usage", prop.allocFlags.usage);
}
void device_pool(Record& r, const cuDeviceGetDefaultMemPool_params& p) {
  r.field("device", p.dev);
  if (r.ok())
    r.field("pool", reinterpret_cast<uintptr_t>(*p.pool_out));
}
void device_pool(Record& r, const cuDeviceGetMemPool_params& p) {
  r.field("device", p.dev);
  if (r.ok())
    r.field("pool", reinterpret_cast<uintptr_t>(*p.pool));
}
void create_pool(Record& r, const cuMemPoolCreate_params& p) {
  if (!r.ok())
    return;
  r.field("pool", reinterpret_cast<uintptr_t>(*p.pool));
  r.field("allocation_type", p.poolProps->allocType);
  r.field("location_type", p.poolProps->location.type);
  r.location_id = p.poolProps->location.id;
  if (p.poolProps->allocType == CU_MEM_ALLOCATION_TYPE_PINNED &&
      p.poolProps->location.type == CU_MEM_LOCATION_TYPE_DEVICE)
    r.field("device", p.poolProps->location.id);
}
void destroy_pool(Record& r, const cuMemPoolDestroy_params& p) {
  r.field("pool", reinterpret_cast<uintptr_t>(p.pool));
}
void reserve(Record& r, const cuMemAddressReserve_params& p) {
  r.field("size", p.size);
  r.field("alignment", p.alignment);
  r.field("requested_addr", p.addr);
  r.field("flags", p.flags);
  if (r.ok())
    r.field("addr", *p.ptr);
}
template <typename P>
void range(Record& r, const P& p) {
  r.field("addr", p.ptr);
  r.field("size", p.size);
}
void map(Record& r, const cuMemMap_params& p) {
  range(r, p);
  r.field("offset", p.offset);
  r.field("handle", p.handle);
  r.field("flags", p.flags);
}
void release(Record& r, const cuMemRelease_params& p) {
  r.field("handle", p.handle);
}
void retain(Record& r, const cuMemRetainAllocationHandle_params& p) {
  r.field("addr", reinterpret_cast<uintptr_t>(p.addr));
  if (r.ok())
    r.field("handle", *p.handle);
}
void import_handle(Record& r, const cuMemImportFromShareableHandle_params& p) {
  r.field("handle_type", p.shHandleType);
  if (r.ok())
    r.field("handle", *p.handle);
}

struct Api {
  CUpti_CallbackId id;
  const char* name;
  const char* action;
  void (*decode)(Record&, const void*);
};
#define API(name, action, decoder)                      \
  {CUPTI_DRIVER_TRACE_CBID_##name,                      \
   #name,                                               \
   action,                                              \
   [](Record& r, const void* p) {                       \
     decoder(r, *static_cast<const name##_params*>(p)); \
   }}
constexpr Api apis[] = {
    API(cuMemAlloc, "alloc", direct),
    API(cuMemAlloc_v2, "alloc", direct),
    API(cuMemAllocPitch, "alloc", pitched),
    API(cuMemAllocPitch_v2, "alloc", pitched),
    API(cuMemAllocManaged, "alloc", managed),
    API(cuMemAllocAsync, "alloc", async_alloc),
    API(cuMemAllocAsync_ptsz, "alloc", async_alloc),
    API(cuMemAllocFromPoolAsync, "alloc", pool_alloc),
    API(cuMemAllocFromPoolAsync_ptsz, "alloc", pool_alloc),
    API(cuDeviceGetDefaultMemPool, "pool_device", device_pool),
    API(cuDeviceGetMemPool, "pool_device", device_pool),
    API(cuMemPoolCreate, "pool_create", create_pool),
    API(cuMemPoolDestroy, "pool_destroy", destroy_pool),
    API(cuMemFree, "free", free_addr),
    API(cuMemFree_v2, "free", free_addr),
    API(cuMemFreeAsync, "free", free_async),
    API(cuMemFreeAsync_ptsz, "free", free_async),
    API(cuMemCreate, "create", create),
    API(cuMemRelease, "release", release),
    API(cuMemAddressReserve, "reserve", reserve),
    API(cuMemAddressFree, "address_free", range),
    API(cuMemMap, "map", map),
    API(cuMemUnmap, "unmap", range),
    API(cuMemRetainAllocationHandle, "retain", retain),
    API(cuMemImportFromShareableHandle, "import", import_handle)};
#undef API

using Block = std::vector<Record>;
struct HistorySnapshot {
  std::vector<std::shared_ptr<const Block>> blocks;
  uint64_t errors;

  py::dict as_dict() const {
    std::vector<void*> pcs;
    std::unordered_map<void*, size_t> pc_index;
    std::vector<torch::unwind::Frame> symbols;
    std::vector<std::string> modules;
    {
      py::gil_scoped_release release;
      for (const auto& block : blocks) {
        for (const auto& r : *block) {
          for (auto pc : r.stack) {
            if (pc_index.try_emplace(pc, pcs.size()).second)
              pcs.push_back(pc);
          }
        }
      }
      if (!pcs.empty()) {
        symbols = torch::unwind::symbolize(pcs, torch::unwind::Mode::fast);
        for (auto pc : pcs) {
          auto lib = torch::unwind::libraryFor(pc);
          modules.push_back(lib ? lib->first : "");
        }
      }
    }
    std::vector<py::dict> frames;
    std::vector<bool> internal;
    for (size_t i = 0; i < pcs.size(); ++i) {
      py::dict f;
      const auto& module = modules[i];
      internal.push_back(
          module.find("/_driver_history.") != std::string::npos ||
          module.find("/libcupti.so") != std::string::npos ||
          module.find("/libcuda.so") != std::string::npos);
      f["module"] = module;
      f["filename"] = i < symbols.size() ? symbols[i].filename : module;
      f["name"] = i < symbols.size() ? symbols[i].funcname : "??";
      f["line"] = i < symbols.size() ? symbols[i].lineno : 0;
      frames.push_back(std::move(f));
    }
    std::map<std::vector<void*>, py::list> stacks;
    py::list events;
    for (const auto& block : blocks) {
      for (const auto& r : *block) {
        py::dict e;
        const auto& api = apis[r.api];
        e["sequence"] = r.sequence;
        e["api"] = api.name;
        e["action"] = api.action;
        e["time_us"] = r.time_us;
        e["thread"] = r.thread;
        e["result"] = static_cast<int>(r.result);
        e["context_id"] = r.context_id;
        e["correlation_id"] = r.correlation_id;
        if (r.duration_ns)
          e["duration_ns"] = *r.duration_ns;
        if (r.context_device) {
          e["context_device"] = *r.context_device;
          if (api.id == CUPTI_DRIVER_TRACE_CBID_cuMemAlloc ||
              api.id == CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2 ||
              api.id == CUPTI_DRIVER_TRACE_CBID_cuMemAllocPitch ||
              api.id == CUPTI_DRIVER_TRACE_CBID_cuMemAllocPitch_v2)
            e["device"] = *r.context_device;
        }
        if (r.location_id)
          e["location_id"] = *r.location_id;
        for (const auto& [name, value] : r.fields)
          e[name] = value;
        if (!r.stack.empty()) {
          auto [it, inserted] = stacks.try_emplace(r.stack);
          if (inserted) {
            for (auto pc : r.stack) {
              auto index = pc_index.at(pc);
              if (it->second.empty() && internal[index])
                continue;
              it->second.append(frames[index]);
            }
          }
          e["frames"] = it->second;
        }
        events.append(std::move(e));
      }
    }
    py::dict result;
    result["version"] = 1;
    result["events"] = std::move(events);
    result["errors"] = errors;
    return result;
  }
};

class DriverCallbacks;
// CUPTI may call back after unsubscribe. A cookie can be retired without
// dereferencing its former owner, including during interpreter finalization.
struct DispatchRegistry {
  std::mutex mutex;
  std::condition_variable idle;
  uintptr_t next_cookie{1};
  std::unordered_map<uintptr_t, DriverCallbacks*> live;
};
DispatchRegistry& registry() {
  static auto* instance = new DispatchRegistry;
  return *instance;
}

class DriverCallbacks {
 public:
  DriverCallbacks(uintptr_t fallback, uintptr_t device_fn)
      : fallback_(reinterpret_cast<CUpti_CallbackFunc>(fallback)),
        get_device_(reinterpret_cast<decltype(&cuptiGetDeviceId)>(device_fn)) {
    auto& reg = registry();
    std::lock_guard lock(reg.mutex);
    cookie_ = reg.next_cookie++;
    reg.live.emplace(cookie_, this);
  }

  ~DriverCallbacks() {
    retire();
  }

  uintptr_t userdata() const {
    return cookie_;
  }

  void retire() {
    auto& reg = registry();
    std::unique_lock lock(reg.mutex);
    reg.live.erase(cookie_);
    reg.idle.wait(lock, [&] { return active_ == 0; });
  }

  static void CUPTIAPI callback(
      void* userdata,
      CUpti_CallbackDomain domain,
      CUpti_CallbackId cbid,
      const void* data) noexcept {
    auto& reg = registry();
    DriverCallbacks* dispatcher;
    {
      std::lock_guard lock(reg.mutex);
      auto it = reg.live.find(reinterpret_cast<uintptr_t>(userdata));
      if (it == reg.live.end())
        return;
      dispatcher = it->second;
      ++dispatcher->active_;
    }
    auto guard = c10::make_scope_exit([&] {
      std::lock_guard lock(reg.mutex);
      if (--dispatcher->active_ == 0 && !reg.live.count(dispatcher->cookie_))
        reg.idle.notify_all();
    });
    auto& self = *dispatcher;
    if (domain == CUPTI_CB_DOMAIN_DRIVER_API) {
      for (size_t i = 0; i < std::size(apis); ++i) {
        if (apis[i].id != cbid)
          continue;
        self.collect(i, *static_cast<const CUpti_CallbackData*>(data));
        if (!self.forward_[i].load(std::memory_order_acquire))
          return;
        break;
      }
    }
    self.fallback_(nullptr, domain, cbid, data);
  }

  void set_forward(int domain, uint32_t cbid, bool enabled) {
    if (domain != CUPTI_CB_DOMAIN_DRIVER_API)
      return;
    for (size_t i = 0; i < std::size(apis); ++i) {
      if (apis[i].id == cbid)
        forward_[i].store(enabled, std::memory_order_release);
    }
  }

  void configure(std::optional<bool> stacks, bool clear) {
    HistorySnapshot discarded;
    std::shared_ptr<Block> tail;
    std::lock_guard lock(mutex_);
    if (clear) {
      ++generation_;
      blocks_.swap(discarded.blocks);
      tail_.swap(tail);
      errors_ = 0;
    }
    stacks_ = stacks;
  }

  HistorySnapshot freeze() {
    std::lock_guard lock(mutex_);
    if (tail_) {
      blocks_.push_back(tail_);
      tail_.reset();
    }
    return {blocks_, errors_};
  }

 private:
  // Python subscriber handlers may also use CUPTI's correlationData. Keep our
  // timing private and support nested driver calls on the same application
  // thread.
  struct Entry {
    uint32_t id;
    Clock::time_point start;
  };
  void collect(size_t index, const CUpti_CallbackData& data) noexcept {
    const auto now = Clock::now();
    bool capture_stack;
    uint64_t generation;
    {
      std::lock_guard lock(mutex_);
      if (!stacks_.has_value())
        return;
      capture_stack = *stacks_;
      generation = generation_;
    }
    try {
      thread_local uint64_t window = 0;
      thread_local c10::SmallVector<Entry, 4> pending;
      if (window != generation) {
        pending.clear();
        window = generation;
      }
      if (data.callbackSite == CUPTI_API_ENTER) {
        pending.push_back({data.correlationId, now});
        return;
      }
      if (!data.functionReturnValue)
        return;
      Record r{};
      auto it =
          std::find_if(pending.rbegin(), pending.rend(), [&](const auto& e) {
            return e.id == data.correlationId;
          });
      if (it != pending.rend()) {
        r.duration_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            now - it->start)
                            .count();
        pending.erase(std::next(it).base());
      }
      r.api = index;
      r.result = *static_cast<const CUresult*>(data.functionReturnValue);
      r.context_id = data.contextUid;
      r.correlation_id = data.correlationId;
      uint32_t device;
      // CUPTI explicitly permits this query from inside a driver callback.
      if (data.context && get_device_ &&
          get_device_(data.context, &device) == CUPTI_SUCCESS)
        r.context_device = device;
      apis[index].decode(r, data.functionParams);
      r.thread = syscall(SYS_gettid);
      r.time_us = std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::system_clock::now().time_since_epoch())
                      .count();
      if (capture_stack) {
        std::array<void*, kMaxFrames> pcs;
        const auto n = ::backtrace(pcs.data(), pcs.size());
        r.stack.assign(pcs.begin(), pcs.begin() + n);
      }
      std::lock_guard lock(mutex_);
      if (generation != generation_)
        return;
      if (!tail_ || tail_->size() == kBlockSize) {
        auto next = std::make_shared<Block>();
        if (tail_)
          blocks_.push_back(tail_);
        tail_ = std::move(next);
      }
      r.sequence = next_sequence_;
      tail_->push_back(std::move(r));
      ++next_sequence_;
    } catch (...) {
      std::lock_guard lock(mutex_);
      if (generation == generation_)
        ++errors_;
    }
  }
  uintptr_t cookie_;
  size_t active_{0};
  uint64_t next_sequence_{0};
  CUpti_CallbackFunc fallback_;
  decltype(&cuptiGetDeviceId) get_device_;
  std::array<std::atomic<bool>, std::size(apis)> forward_{};
  std::mutex mutex_;
  std::vector<std::shared_ptr<const Block>> blocks_;
  std::shared_ptr<Block> tail_;
  uint64_t generation_{0}, errors_{0};
  std::optional<bool> stacks_;
};
} // namespace

PYBIND11_MODULE(_driver_history, m, py::mod_gil_not_used()) {
  py::tuple ids(std::size(apis));
  for (size_t i = 0; i < std::size(apis); ++i)
    ids[i] = apis[i].id;
  m.attr("cbids") = ids;
  m.attr("callback_address") =
      reinterpret_cast<uintptr_t>(&DriverCallbacks::callback);
  py::class_<HistorySnapshot>(m, "HistorySnapshot")
      .def("as_dict", &HistorySnapshot::as_dict);
  py::class_<DriverCallbacks>(m, "DriverCallbacks")
      .def(py::init<uintptr_t, uintptr_t>())
      .def_property_readonly("userdata", &DriverCallbacks::userdata)
      .def(
          "retire",
          &DriverCallbacks::retire,
          py::call_guard<py::gil_scoped_release>())
      .def("set_forward", &DriverCallbacks::set_forward)
      .def("configure", &DriverCallbacks::configure)
      .def(
          "freeze",
          &DriverCallbacks::freeze,
          py::call_guard<py::gil_scoped_release>());
}
