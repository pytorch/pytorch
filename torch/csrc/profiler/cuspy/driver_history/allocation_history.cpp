#include <c10/util/Type.h>
#include <cupti.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <mutex>
#include <optional>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace py = pybind11;
namespace {
constexpr size_t kMaxFrames = 64;

struct Record {
  uint64_t size{}, output{};
  const char* api{};
  int location{-1}, device{-1};
  int64_t time_us{}, thread{};
  std::vector<void*> stack;
};

template <typename Params>
void direct(Record& event, const void* args) {
  const auto& p = *static_cast<const Params*>(args);
  event.size = p.bytesize;
  event.output = *p.dptr;
}

template <typename Params>
void pitched(Record& event, const void* args) {
  const auto& p = *static_cast<const Params*>(args);
  event.size = uint64_t(*p.pPitch) * p.Height;
  event.output = *p.dptr;
}

void backing(Record& event, const void* args) {
  const auto& p = *static_cast<const cuMemCreate_params*>(args);
  event.size = p.size;
  event.output = *p.handle;
  event.location = p.prop->location.type;
  if (event.location == CU_MEM_LOCATION_TYPE_DEVICE) {
    event.device = p.prop->location.id;
  }
}

struct Api {
  CUpti_CallbackId id;
  const char* name;
  void (*decode)(Record&, const void*);
};
#define DIRECT(name) \
  {CUPTI_DRIVER_TRACE_CBID_##name, #name, direct<name##_params>}
constexpr Api apis[] = {
    DIRECT(cuMemAlloc),
    DIRECT(cuMemAlloc_v2),
    {CUPTI_DRIVER_TRACE_CBID_cuMemAllocPitch,
     "cuMemAllocPitch",
     pitched<cuMemAllocPitch_params>},
    {CUPTI_DRIVER_TRACE_CBID_cuMemAllocPitch_v2,
     "cuMemAllocPitch_v2",
     pitched<cuMemAllocPitch_v2_params>},
    DIRECT(cuMemAllocManaged),
    DIRECT(cuMemAllocAsync),
    DIRECT(cuMemAllocAsync_ptsz),
    DIRECT(cuMemAllocFromPoolAsync),
    DIRECT(cuMemAllocFromPoolAsync_ptsz),
    {CUPTI_DRIVER_TRACE_CBID_cuMemCreate, "cuMemCreate", backing}};
#undef DIRECT

std::string describe_frame(void* pc) {
  Dl_info info{};
  std::ostringstream text;
  if (dladdr(pc, &info) && info.dli_fname) {
    const auto base = info.dli_saddr ? info.dli_saddr : info.dli_fbase;
    text << (info.dli_sname ? c10::demangle(info.dli_sname)
                            : "<unknown function>")
         << " + 0x" << std::hex
         << (reinterpret_cast<uintptr_t>(pc) -
             reinterpret_cast<uintptr_t>(base))
         << " (" << pc << " in " << info.dli_fname << ')';
  } else {
    text << "[" << pc << "]";
  }
  return std::move(text).str();
}

struct HistorySnapshot {
  std::deque<Record> records;
  uint64_t errors;

  py::dict as_dict() const {
    // Resolve each unique PC once, outside both history locks and the GIL.
    std::unordered_map<void*, std::string> frames;
    {
      py::gil_scoped_release release;
      for (const auto& record : records) {
        for (auto* pc : record.stack) {
          auto [it, inserted] = frames.try_emplace(pc);
          if (inserted) {
            it->second = describe_frame(pc);
          }
        }
      }
    }
    py::list events;
    for (const auto& r : records) {
      py::dict entry;
      entry["api"] = r.api;
      entry["time_us"] = r.time_us;
      entry["thread"] = r.thread;
      entry["size"] = r.size;
      if (r.location >= 0) {
        entry["handle"] = r.output;
        entry["location_type"] = r.location;
        if (r.device >= 0) {
          entry["device"] = r.device;
        }
      } else {
        entry["addr"] = r.output;
      }
      if (!r.stack.empty()) {
        std::ostringstream stack;
        for (size_t i = 0; i < r.stack.size(); ++i) {
          stack << "frame #" << i << ": " << frames.at(r.stack[i]) << '\n';
        }
        entry["native_stack"] = std::move(stack).str();
      }
      events.append(std::move(entry));
    }
    py::dict result;
    result["events"] = std::move(events);
    result["errors"] = errors;
    return result;
  }
};

class DriverCallbacks {
 public:
  explicit DriverCallbacks(uintptr_t fallback)
      : fallback_(reinterpret_cast<CUpti_CallbackFunc>(fallback)) {}

  // Allocation callbacks may run with the allocator mutex held. Never enter
  // Python for the memory recorder. Only forward to explicitly registered
  // Python consumers of this key, preserving the existing subscriber contract.
  static void CUPTIAPI callback(
      void* userdata,
      CUpti_CallbackDomain domain,
      CUpti_CallbackId cbid,
      const void* data) noexcept {
    auto& self = *static_cast<DriverCallbacks*>(userdata);
    if (domain == CUPTI_CB_DOMAIN_DRIVER_API) {
      for (size_t i = 0; i < std::size(apis); ++i) {
        if (apis[i].id == cbid) {
          self.collect(apis[i], *static_cast<const CUpti_CallbackData*>(data));
          if (!self.forward_[i].load(std::memory_order_acquire)) {
            return;
          }
          break;
        }
      }
    }
    self.fallback_(nullptr, domain, cbid, data);
  }

  void set_forward(int domain, uint32_t cbid, bool enabled) {
    if (domain == CUPTI_CB_DOMAIN_DRIVER_API) {
      for (size_t i = 0; i < std::size(apis); ++i) {
        if (apis[i].id == cbid) {
          forward_[i].store(enabled, std::memory_order_release);
        }
      }
    }
  }

  void configure(std::optional<bool> stacks, bool clear) {
    std::lock_guard lock(mutex_);
    if (clear) {
      ++generation_;
      records_.clear();
      errors_ = 0;
    }
    stacks_ = stacks;
  }

  HistorySnapshot freeze() {
    std::lock_guard lock(mutex_);
    return {records_, errors_};
  }

 private:
  void collect(const Api& api, const CUpti_CallbackData& data) noexcept {
    if (data.callbackSite != CUPTI_API_EXIT || !data.functionReturnValue ||
        *static_cast<const CUresult*>(data.functionReturnValue) !=
            CUDA_SUCCESS) {
      return;
    }
    bool capture_stack;
    uint64_t generation;
    {
      std::lock_guard lock(mutex_);
      if (!stacks_.has_value()) {
        return;
      }
      capture_stack = *stacks_;
      generation = generation_;
    }
    try {
      Record r;
      r.api = api.name;
      api.decode(r, data.functionParams);
      r.thread = syscall(SYS_gettid);
      r.time_us = std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::system_clock::now().time_since_epoch())
                      .count();
      if (capture_stack) {
        std::array<void*, kMaxFrames> pcs;
        const int n = ::backtrace(pcs.data(), pcs.size());
        r.stack.assign(pcs.begin(), pcs.begin() + n);
      }
      std::lock_guard lock(mutex_);
      if (generation != generation_) {
        return; // A concurrent clear or stop ended this recording window.
      }
      records_.push_back(std::move(r));
    } catch (...) {
      std::lock_guard lock(mutex_);
      if (generation == generation_) {
        ++errors_;
      }
    }
  }

  CUpti_CallbackFunc fallback_;
  std::array<std::atomic<bool>, std::size(apis)> forward_{};
  std::mutex mutex_;
  std::deque<Record> records_;
  uint64_t generation_{0};
  uint64_t errors_{0};
  std::optional<bool> stacks_;
};
} // namespace

PYBIND11_MODULE(_driver_history, m, py::mod_gil_not_used()) {
  py::tuple ids(std::size(apis));
  for (size_t i = 0; i < std::size(apis); ++i) {
    ids[i] = apis[i].id;
  }
  m.attr("cbids") = ids;
  m.attr("callback_address") =
      reinterpret_cast<uintptr_t>(&DriverCallbacks::callback);
  py::class_<HistorySnapshot>(m, "HistorySnapshot")
      .def("as_dict", &HistorySnapshot::as_dict);
  py::class_<DriverCallbacks>(m, "DriverCallbacks")
      .def(py::init<uintptr_t>())
      .def_property_readonly(
          "userdata",
          [](DriverCallbacks& d) { return reinterpret_cast<uintptr_t>(&d); })
      .def("set_forward", &DriverCallbacks::set_forward)
      .def("configure", &DriverCallbacks::configure)
      .def("freeze", &DriverCallbacks::freeze);
}
