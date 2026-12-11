#pragma once

#include <torch/csrc/utils/pybind.h>

#include <memory>

namespace torch::distributed::ibverbs {

// pybind11 holder that releases the GIL before dropping its shared_ptr,
// including for types deriving from std::enable_shared_from_this.
template <typename T>
class SharedPtrNoGilDestructor {
 public:
  using element_type = T;

  SharedPtrNoGilDestructor() = default;
  SharedPtrNoGilDestructor(const SharedPtrNoGilDestructor&) = default;
  SharedPtrNoGilDestructor(SharedPtrNoGilDestructor&&) noexcept = default;
  SharedPtrNoGilDestructor& operator=(const SharedPtrNoGilDestructor&) =
      default;
  SharedPtrNoGilDestructor& operator=(SharedPtrNoGilDestructor&&) noexcept =
      default;
  /* implicit */ SharedPtrNoGilDestructor(std::shared_ptr<T> impl)
      : impl_(std::move(impl)) {}
  explicit SharedPtrNoGilDestructor(T* raw) : impl_(raw) {}
  // NOLINTNEXTLINE(bugprone-exception-escape)
  ~SharedPtrNoGilDestructor() {
    if (impl_) {
      if (Py_IsInitialized() && PyGILState_Check()) {
        py::gil_scoped_release release;
        impl_.reset();
      } else {
        impl_.reset();
      }
    }
  }

  T& operator*() const noexcept {
    return *impl_;
  }
  T* operator->() const noexcept {
    return impl_.get();
  }
  T* get() const noexcept {
    return impl_.get();
  }
  const std::shared_ptr<T>& shared() const noexcept {
    return impl_;
  }
  explicit operator bool() const noexcept {
    return static_cast<bool>(impl_);
  }

 private:
  std::shared_ptr<T> impl_;
};

} // namespace torch::distributed::ibverbs

PYBIND11_DECLARE_HOLDER_TYPE(
    T,
    torch::distributed::ibverbs::SharedPtrNoGilDestructor<T>,
    false)
