#pragma once

#include <cstdio>
#include <filesystem>
#include <string>

#ifdef _WIN32
#include <c10/util/Unicode.h>
#endif

namespace caffe2::serialize::detail {

// Keep narrow filenames in the caller's encoding. Only native paths need
// conversion for archive record names and diagnostics.
inline const std::string& filenameString(const std::string& name) {
  return name;
}

inline std::string filenameString(const std::filesystem::path& path) {
#ifdef _WIN32
  return c10::u16u8(path.native());
#else
  return path.native();
#endif
}

inline FILE* openFile(const char* name) {
  return std::fopen(name, "rb");
}

#ifdef _WIN32
inline FILE* openFile(const wchar_t* name) {
  return _wfopen(name, L"rb");
}
#endif

} // namespace caffe2::serialize::detail
