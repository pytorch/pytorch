#include <torch/csrc/utils/python_symnode.h>

#include <c10/util/hash.h>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <tuple>
#include <unordered_map>

namespace torch {

namespace {
std::atomic<bool> symnode_cache_enabled{[] {
  const char* value = std::getenv("TORCH_SYMNODE_CACHE");
  return value && std::string_view(value) == "1";
}()};
std::atomic<uint64_t> cache_hits{0}, cache_misses{0}, wrap_hits{0},
    materializations{0}, int_hits{0}, metadata_snapshots{0};

std::shared_ptr<c10::SafePyObject> safe_object(py::object value) {
  return std::make_shared<c10::SafePyObject>(
      value.release().ptr(), getPyInterpreter());
}

const py::object& symnode_class() {
#if IS_PYBIND_2_13_PLUS
  PYBIND11_CONSTINIT static py::gil_safe_call_once_and_store<py::object>
      storage;
  return storage
      .call_once_and_store_result([]() -> py::object {
        return py::module_::import("torch.fx.experimental.sym_node")
            .attr("SymNode");
      })
      .get_stored();
#else
  // Keep the class alive without running a destructor after Python shutdown.
  static auto* cls = new py::object(
      py::module_::import("torch.fx.experimental.sym_node").attr("SymNode"));
  return *cls;
#endif
}

bool can_cache_now(const c10::SafePyObject& shape_env) {
  if (!symnode_cache_enabled.load(std::memory_order_relaxed)) {
    return false;
  }
  py::gil_scoped_acquire acquire;
  return symnode_class()
      .attr("_can_use_native_cache")(
          py::handle(shape_env.ptr(getPyInterpreter())))
      .cast<bool>();
}
} // namespace

namespace impl {

struct SymNodeCacheData {
  SymNodeCacheData(
      py::object expr,
      py::object constant,
      PyObject* pytype,
      int64_t hint,
      bool optimized_summation)
      : expr(expr.release().ptr(), getPyInterpreter()),
        constant(constant.release().ptr(), getPyInterpreter()),
        pytype(pytype),
        hint(hint),
        optimized_summation(optimized_summation) {}

  // Keep ShapeEnv on the adapter so cache entries cannot retain their owner.
  c10::SafePyObject expr;
  c10::SafePyObject constant;
  PyObject* pytype;
  int64_t hint;
  bool optimized_summation;
  uint64_t int_epoch = UINT64_MAX;
  std::optional<int64_t> int_value;
};

// ShapeEnv state is covered by invalidation. Only int/bool operands are
// eligible, so rhs type cannot promote the result. Constant markers and valid
// summation flags do not change arithmetic semantics.
// Fields: op, lhs, rhs, lhs_type, lhs_hint, rhs_hint.
using SymNodeCacheKey = std::
    tuple<std::string_view, PyObject*, PyObject*, PyObject*, int64_t, int64_t>;

struct SymNodeCacheEntry {
  // Retaining the operand expressions prevents address reuse in keys.
  std::shared_ptr<SymNodeCacheData> lhs, rhs, result;
};

struct SymNodeCache {
  std::mutex mutex;
  uint64_t epoch = 0;
  std::unordered_map<
      SymNodeCacheKey,
      SymNodeCacheEntry,
      c10::hash<SymNodeCacheKey>>
      entries;
  std::unordered_map<int64_t, std::shared_ptr<SymNodeCacheData>> integers;

  void invalidate() {
    decltype(entries) old_entries;
    {
      std::lock_guard<std::mutex> lock(mutex);
      old_entries.swap(entries);
      ++epoch;
    }
    // SafePyObject destruction can acquire the GIL; never do it under mutex.
  }

  void clear() {
    decltype(entries) old_entries;
    decltype(integers) old_integers;
    {
      std::lock_guard<std::mutex> lock(mutex);
      old_entries.swap(entries);
      old_integers.swap(integers);
      ++epoch;
    }
    // SafePyObject destruction can acquire the GIL; never do it under mutex.
  }
};

PythonSymNodeImpl::PythonSymNodeImpl(py::object pyobj)
    : pyobj_(safe_object(std::move(pyobj))), pyobj_ready_(true) {}

bool PythonSymNodeImpl::init_cache_() {
  if (cache_ready_.load(std::memory_order_acquire)) {
    return true;
  }
  py::gil_scoped_acquire acquire;
  std::unique_lock<std::mutex> lock(init_mutex_, std::defer_lock);
  if (!lock.try_lock()) {
    py::gil_scoped_release release;
    lock.lock();
  }
  if (cache_ready_.load(std::memory_order_relaxed)) {
    return true;
  }
  auto obj = getPyObj();
  if (Py_TYPE(obj.ptr()) !=
      reinterpret_cast<PyTypeObject*>(symnode_class().ptr())) {
    return false;
  }
  py::object env = obj.attr("shape_env");
  py::object type = obj.attr("pytype");
  py::object hint = obj.attr("_hint");
  if (env.is_none() ||
      !(type.ptr() == reinterpret_cast<PyObject*>(&PyLong_Type) ||
        type.ptr() == reinterpret_cast<PyObject*>(&PyBool_Type)) ||
      !(PyLong_CheckExact(hint.ptr()) || PyBool_Check(hint.ptr()))) {
    return false;
  }
  int overflow = 0;
  auto hint_value = PyLong_AsLongLongAndOverflow(hint.ptr(), &overflow);
  if (overflow) {
    return false;
  }
  auto native_cache = env.attr("_native_symnode_cache");
  if (native_cache.is_none()) {
    return false;
  }
  cache_ = native_cache.cast<std::shared_ptr<SymNodeCache>>();
  shape_env_ = safe_object(env);
  data_ = std::make_shared<SymNodeCacheData>(
      obj.attr("_expr"),
      obj.attr("constant"),
      type.ptr(),
      hint_value,
      obj.attr("_optimized_summation").cast<bool>());
  metadata_snapshots.fetch_add(1, std::memory_order_relaxed);
  cache_ready_.store(true, std::memory_order_release);
  return true;
}

PythonSymNodeImpl::PythonSymNodeImpl(
    std::shared_ptr<SymNodeCache> cache,
    std::shared_ptr<SymNodeCacheData> data,
    std::shared_ptr<c10::SafePyObject> shape_env)
    : cache_(std::move(cache)),
      data_(std::move(data)),
      shape_env_(std::move(shape_env)),
      cache_ready_(true) {}

py::handle PythonSymNodeImpl::getPyObj() const {
  if (!pyobj_ready_.load(std::memory_order_acquire)) {
    // Materialize a distinct Python identity without rerunning symbolic
    // algebra.
    py::gil_scoped_acquire acquire;
    std::unique_lock<std::mutex> lock(init_mutex_, std::defer_lock);
    if (!lock.try_lock()) {
      py::gil_scoped_release release;
      lock.lock();
    }
    if (pyobj_ready_.load(std::memory_order_relaxed)) {
      return py::handle(pyobj_->ptr(getPyInterpreter()));
    }
    py::object hint = data_->pytype == reinterpret_cast<PyObject*>(&PyBool_Type)
        ? py::object(py::bool_(data_->hint != 0))
        : py::object(py::int_(data_->hint));
    auto obj = symnode_class().attr("_from_native_cache")(
        py::handle(data_->expr.ptr(getPyInterpreter())),
        py::handle(shape_env_->ptr(getPyInterpreter())),
        py::handle(data_->pytype),
        hint,
        py::handle(data_->constant.ptr(getPyInterpreter())),
        data_->optimized_summation);
    pyobj_ = safe_object(std::move(obj));
    pyobj_ready_.store(true, std::memory_order_release);
    materializations.fetch_add(1, std::memory_order_relaxed);
  }
  return py::handle(pyobj_->ptr(getPyInterpreter()));
}

bool PythonSymNodeImpl::is_int() {
  if (cache_ready_.load(std::memory_order_acquire)) {
    return data_->pytype == reinterpret_cast<PyObject*>(&PyLong_Type);
  }
  py::gil_scoped_acquire acquire;
  return getPyObj().attr("is_int")().is(py::handle(Py_True));
}

bool PythonSymNodeImpl::is_float() {
  if (cache_ready_.load(std::memory_order_acquire)) {
    return false;
  }
  py::gil_scoped_acquire acquire;
  return getPyObj().attr("is_float")().is(py::handle(Py_True));
}

bool PythonSymNodeImpl::is_bool() {
  if (cache_ready_.load(std::memory_order_acquire)) {
    return data_->pytype == reinterpret_cast<PyObject*>(&PyBool_Type);
  }
  py::gil_scoped_acquire acquire;
  return getPyObj().attr("is_bool")().is(py::handle(Py_True));
}

std::optional<int64_t> PythonSymNodeImpl::maybe_as_int() {
  uint64_t epoch = 0;
  // This query does not dispatch or trace. Its memo depends only on ShapeEnv
  // replacements and ranges; metadata-only views must not initialize it.
  bool eligible = cache_ready_.load(std::memory_order_acquire) &&
      symnode_cache_enabled.load(std::memory_order_relaxed);
  if (eligible) {
    std::lock_guard<std::mutex> lock(cache_->mutex);
    epoch = cache_->epoch;
    if (data_->int_epoch == epoch) {
      int_hits.fetch_add(1, std::memory_order_relaxed);
      return data_->int_value;
    }
  }
  py::gil_scoped_acquire acquire;
  auto result =
      getPyObj().attr("maybe_as_int")().cast<std::optional<int64_t>>();
  if (eligible) {
    std::lock_guard<std::mutex> lock(cache_->mutex);
    if (cache_->epoch == epoch) {
      data_->int_value = result;
      data_->int_epoch = epoch;
    }
  }
  return result;
}

c10::SymNode PythonSymNodeImpl::wrap_int(int64_t num) {
  py::gil_scoped_acquire acquire;
  // Wrapping literals does not dispatch or trace, but validation needs their
  // fx_node and the normal constructor's hint checks.
  bool eligible = symnode_cache_enabled.load(std::memory_order_relaxed) &&
      init_cache_() &&
      !py::handle(shape_env_->ptr(getPyInterpreter()))
           .attr("_translation_validation_enabled")
           .cast<bool>();
  if (eligible) {
    std::shared_ptr<SymNodeCacheData> found;
    {
      std::lock_guard<std::mutex> lock(cache_->mutex);
      auto it = cache_->integers.find(num);
      if (it != cache_->integers.end()) {
        found = it->second;
      }
    }
    if (found) {
      wrap_hits.fetch_add(1, std::memory_order_relaxed);
      return c10::make_intrusive<PythonSymNodeImpl>(
          cache_, std::move(found), shape_env_);
    }
  }
  auto result =
      c10::make_intrusive<PythonSymNodeImpl>(getPyObj().attr("wrap_int")(num));
  if (eligible && result->init_cache_()) {
    std::lock_guard<std::mutex> lock(cache_->mutex);
    if (cache_->integers.size() < 1024) {
      cache_->integers.emplace(num, result->data_);
    }
  }
  return result;
}

c10::SymNode PythonSymNodeImpl::dispatch_common_(
    const char* fname,
    const c10::SymNode& other) {
  auto* rhs = dynamic_cast<PythonSymNodeImpl*>(other.get());
  TORCH_CHECK(rhs);
  const std::string_view op(fname);
  bool eligible = symnode_cache_enabled.load(std::memory_order_relaxed) &&
      (op == "add" || op == "sub" || op == "mul" || op == "int_floordiv" ||
       op == "eq" || op == "ne" || op == "lt" || op == "le" || op == "gt" ||
       op == "ge" || op == "sym_min" || op == "sym_max" || op == "sym_and" ||
       op == "sym_or");
  if (eligible) {
    eligible = init_cache_() && rhs->init_cache_() && cache_ == rhs->cache_ &&
        can_cache_now(*shape_env_);
  }
  SymNodeCacheKey key{};
  uint64_t epoch = 0;
  if (eligible) {
    key = {
        op,
        data_->expr.ptr(getPyInterpreter()),
        rhs->data_->expr.ptr(getPyInterpreter()),
        data_->pytype,
        data_->hint,
        rhs->data_->hint};
    std::shared_ptr<SymNodeCacheData> found;
    {
      std::lock_guard<std::mutex> lock(cache_->mutex);
      epoch = cache_->epoch;
      auto it = cache_->entries.find(key);
      if (it != cache_->entries.end()) {
        found = it->second.result;
      }
    }
    if (found) {
      cache_hits.fetch_add(1, std::memory_order_relaxed);
      return c10::make_intrusive<PythonSymNodeImpl>(
          cache_, std::move(found), shape_env_);
    }
    cache_misses.fetch_add(1, std::memory_order_relaxed);
  }
  py::gil_scoped_acquire acquire;
  auto result = c10::make_intrusive<PythonSymNodeImpl>(
      getPyObj().attr(fname)(rhs->getPyObj()));
  if (eligible && result->init_cache_()) {
    std::lock_guard<std::mutex> lock(cache_->mutex);
    if (cache_->epoch == epoch && cache_->entries.size() < 4096) {
      cache_->entries.emplace(
          key, SymNodeCacheEntry{data_, rhs->data_, result->data_});
    }
  }
  return result;
}
} // namespace impl

void initSymNodeCache(py::module_& module) {
  py::class_<impl::SymNodeCache, std::shared_ptr<impl::SymNodeCache>>(
      module, "_SymNodeCache")
      .def(py::init<>())
      .def("invalidate", &impl::SymNodeCache::invalidate)
      .def("clear", &impl::SymNodeCache::clear)
      .def(
          "__deepcopy__",
          [](const impl::SymNodeCache&, const py::dict&) {
            return std::make_shared<impl::SymNodeCache>();
          })
      .def(py::pickle(
          [](const impl::SymNodeCache&) { return py::tuple(); },
          [](const py::tuple&) {
            return std::make_shared<impl::SymNodeCache>();
          }));
  module.def("_symnode_cache_enabled", [] {
    return symnode_cache_enabled.load(std::memory_order_relaxed);
  });
  module.def("_set_symnode_cache_enabled", [](bool enabled) {
    symnode_cache_enabled.store(enabled, std::memory_order_relaxed);
  });
  module.def("_symnode_cache_stats", [] {
    py::dict result;
    result["hits"] = cache_hits.load();
    result["misses"] = cache_misses.load();
    result["wrap_int_hits"] = wrap_hits.load();
    result["maybe_as_int_hits"] = int_hits.load();
    result["materializations"] = materializations.load();
    result["metadata_snapshots"] = metadata_snapshots.load();
    return result;
  });
}

py::handle get_symint_class() {
  // NB: leak
#if IS_PYBIND_2_13_PLUS
  PYBIND11_CONSTINIT static py::gil_safe_call_once_and_store<py::object>
      storage;
  return storage
      .call_once_and_store_result([]() -> py::object {
        return py::module::import("torch").attr("SymInt");
      })
      .get_stored();
#else
  static py::handle symint_class =
      py::object(py::module::import("torch").attr("SymInt")).release();
  return symint_class;
#endif
}

py::handle get_symfloat_class() {
  // NB: leak
#if IS_PYBIND_2_13_PLUS
  PYBIND11_CONSTINIT static py::gil_safe_call_once_and_store<py::object>
      storage;
  return storage
      .call_once_and_store_result([]() -> py::object {
        return py::module::import("torch").attr("SymFloat");
      })
      .get_stored();
#else
  static py::handle symfloat_class =
      py::object(py::module::import("torch").attr("SymFloat")).release();
  return symfloat_class;
#endif
}

py::handle get_symbool_class() {
  // NB: leak
#if IS_PYBIND_2_13_PLUS
  PYBIND11_CONSTINIT static py::gil_safe_call_once_and_store<py::object>
      storage;
  return storage
      .call_once_and_store_result([]() -> py::object {
        return py::module::import("torch").attr("SymBool");
      })
      .get_stored();
#else
  static py::handle symbool_class =
      py::object(py::module::import("torch").attr("SymBool")).release();
  return symbool_class;
#endif
}

py::handle get_dynint_class() {
  // NB: leak
#if IS_PYBIND_2_13_PLUS
  PYBIND11_CONSTINIT static py::gil_safe_call_once_and_store<py::object>
      storage;
  return storage
      .call_once_and_store_result([]() -> py::object {
        return py::module::import("torch.fx.experimental.sym_node")
            .attr("DynamicInt");
      })
      .get_stored();
#else
  static py::handle symbool_class =
      py::object(py::module::import("torch.fx.experimental.sym_node")
                     .attr("DynamicInt"))
          .release();
  return symbool_class;
#endif
}

} // namespace torch
