#pragma once

#ifdef _WIN32

#include <c10/util/Exception.h>
#include <c10/util/win32-headers.h>

#include <string_view>

namespace at::detail {

inline void* map_file_view(
    HANDLE mapping,
    DWORD access,
    std::string_view filename,
    decltype(&::MapViewOfFile) map_view = ::MapViewOfFile) {
  void* view = map_view(mapping, access, 0, 0, 0);
  TORCH_CHECK(
      view,
      "could not map view of file <",
      filename,
      ">; error code: <",
      GetLastError(),
      ">");
  return view;
}

} // namespace at::detail

#endif // _WIN32
