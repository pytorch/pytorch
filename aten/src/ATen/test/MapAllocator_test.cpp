#include <gtest/gtest.h>

#include <ATen/detail/WindowsFileMapping.h>

namespace {

void* WINAPI fail_map_view(HANDLE, DWORD, DWORD, DWORD, SIZE_T) {
  SetLastError(ERROR_NOT_ENOUGH_MEMORY);
  return nullptr;
}

TEST(MapAllocatorTest, FileMappingErrorIncludesPathAndWindowsErrorCode) {
  try {
    at::detail::map_file_view(
        nullptr, FILE_MAP_COPY, "test.bin", fail_map_view);
    FAIL() << "Expected a mapping error";
  } catch (const c10::Error& error) {
    const std::string_view message(error.what_without_backtrace());
    EXPECT_NE(
        message.find("could not map view of file <test.bin>"), message.npos);
    EXPECT_NE(message.find("error code: <8>"), message.npos);
  }
}

} // namespace
