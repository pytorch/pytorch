#pragma once

#include <caffe2/serialize/inline_container.h>
#include <torch/csrc/utils/pybind.h>

#ifdef _WIN32
#include <c10/util/Unicode.h>
#include <pybind11/stl.h>
#include <filesystem>
#include <variant>
#endif

namespace torch::jit::python {

// Only Python str has a known encoding. Keep bytes and native C++ filenames
// on the original narrow path, even if the bytes happen to be valid UTF-8.
#ifdef _WIN32
using Filename = std::variant<py::str, std::string>;

inline bool needsWidePath(const Filename& name) {
  const auto* str = std::get_if<py::str>(&name);
  return str && !PyUnicode_IS_ASCII(str->ptr());
}

inline std::string filenameBytes(const Filename& name) {
  if (const auto* str = std::get_if<py::str>(&name)) {
    return str->cast<std::string>();
  }
  return std::get<std::string>(name);
}

inline std::filesystem::path widePath(const Filename& name) {
  return std::get<py::str>(name).cast<std::wstring>();
}

inline std::ifstream openInput(const Filename& name) {
  std::ifstream in(widePath(name), std::ios::binary);
  TORCH_CHECK(in, "open file failed, file path: ", filenameBytes(name));
  return in;
}

inline std::ofstream openOutput(const Filename& name) {
  auto path = widePath(name);
  std::error_code ec;
  TORCH_CHECK(
      !path.has_parent_path() ||
          std::filesystem::is_directory(path.parent_path(), ec),
      "Parent directory ",
      c10::u16u8(path.parent_path().native()),
      " does not exist.");
  std::ofstream out(path, std::ios::binary);
  TORCH_CHECK(out, "File ", filenameBytes(name), " cannot be opened.");
  out.exceptions(std::ios::failbit | std::ios::badbit);
  return out;
}
#else
using Filename = std::string;

inline const std::string& filenameBytes(const Filename& name) {
  return name;
}
#endif

template <typename F>
auto withInput(const Filename& name, F&& read) {
#ifdef _WIN32
  if (needsWidePath(name)) {
    auto in = openInput(name);
    return read(in);
  }
#endif
  const auto& filename = filenameBytes(name);
  return read(filename);
}

} // namespace torch::jit::python

namespace caffe2::serialize::detail {

struct PythonArchiveWriter {
  static std::unique_ptr<PyTorchStreamWriter> create(
      const torch::jit::python::Filename& name,
      bool compute_crc32 = true,
      uint64_t alignment = 64) {
#ifdef _WIN32
    using namespace torch::jit::python;
    if (needsWidePath(name)) {
      return std::unique_ptr<PyTorchStreamWriter>(new PyTorchStreamWriter(
          filenameBytes(name),
          [&name] { return openOutput(name); },
          compute_crc32,
          alignment));
    }
#endif
    return std::make_unique<PyTorchStreamWriter>(
        torch::jit::python::filenameBytes(name), compute_crc32, alignment);
  }
};

} // namespace caffe2::serialize::detail
