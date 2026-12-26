#include <ATen/hipdnn/GraphSupport.h>

#if AT_HIPDNN_ENABLED()

#include <c10/hip/HIPFunctions.h>
#include <c10/util/Exception.h>
#include <c10/util/hash.h>

#include <exception>
#include <functional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>

namespace at::native::hipdnn {

GraphKey& GraphKey::add(const Tensor& tensor) {
  if (!tensor.defined()) {
    return add(-1);
  }
  add(static_cast<int64_t>(tensor.scalar_type()));
  add(tensor.dim());
  for (const auto size : tensor.sizes()) {
    add(size);
  }
  for (const auto stride : tensor.strides()) {
    add(stride);
  }
  return *this;
}

GraphKey& GraphKey::add(const std::optional<Tensor>& tensor) {
  return tensor.has_value() ? add(*tensor) : add(-1);
}

size_t GraphKey::hash() const {
  size_t seed = std::hash<std::string_view>{}(op_);
  for (const auto word : words_) {
    seed = c10::hash_combine(seed, static_cast<size_t>(word));
  }
  return seed;
}

namespace {

struct SupportEntry {
  bool supported;
  std::string reason;
};

struct GraphKeyHash {
  size_t operator()(const GraphKey& key) const {
    return key.hash();
  }
};

// Entries are never erased, so a pointer to one stays valid after the lock is
// released.
class SupportCache {
 public:
  const SupportEntry* find(const GraphKey& key) const {
    std::shared_lock lock(mutex_);
    const auto it = entries_.find(key);
    return it == entries_.end() ? nullptr : &it->second;
  }

  // Keeps the first answer when two threads check the same key at once.
  const SupportEntry& insert(GraphKey key, SupportEntry entry) {
    std::unique_lock lock(mutex_);
    return entries_.try_emplace(std::move(key), std::move(entry)).first->second;
  }

 private:
  mutable std::shared_mutex mutex_;
  std::unordered_map<GraphKey, SupportEntry, GraphKeyHash> entries_;
};

SupportCache& support_cache() {
  // Leaked so that checks running during process teardown never see a
  // destroyed cache.
  static auto* cache = new SupportCache();
  return *cache;
}

SupportEntry query_support(
    c10::function_ref<Graphs()> describe,
    cudnnHandle_t handle) {
  try {
    for (auto& graph : describe()) {
      auto err = graph->validate();
      if (err.is_good()) {
        err = graph->is_supported_ext(handle, {cudnn_frontend::HeurMode_t::A});
      }
      if (!err.is_good()) {
        return {false, err.get_message()};
      }
    }
    return {true, {}};
  } catch (const c10::Error& e) {
    return {false, e.msg()};
  } catch (const std::exception& e) {
    return {false, e.what()};
  }
}

} // namespace

bool check_support(
    GraphKey key,
    c10::function_ref<Graphs()> describe,
    std::string* reason) {
  key.add(c10::cuda::current_device());
  auto& cache = support_cache();
  const SupportEntry* entry = cache.find(key);
  if (entry == nullptr) {
    cudnnHandle_t handle = nullptr;
    try {
      handle = getCudnnHandle();
    } catch (const c10::Error& e) {
      // Not cached: failing to get a handle says nothing about the graph.
      if (reason != nullptr) {
        *reason = e.msg();
      }
      return false;
    }
    entry = &cache.insert(std::move(key), query_support(describe, handle));
  }
  if (!entry->supported && reason != nullptr) {
    *reason = entry->reason;
  }
  return entry->supported;
}

} // namespace at::native::hipdnn

#endif // AT_HIPDNN_ENABLED()
