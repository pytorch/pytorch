#pragma once

#include <c10/util/Exception.h>
#include <caffe2/serialize/file_path.h>
#include <torch/csrc/jit/serialization/flatbuffer_serializer.h>

#include <fstream>

namespace torch::jit::detail {

template <typename Path>
void writeFlatbuffer(const Path& filename, const DetachedBuffer& buffer) {
  std::ofstream out(filename, std::ios::binary);
  out.write(
      static_cast<const char*>(buffer.data()),
      static_cast<std::streamsize>(buffer.size()));
  out.close();
  TORCH_CHECK(
      !out.fail(),
      "Failed to write FlatBuffer to ",
      caffe2::serialize::detail::filenameString(filename));
}

} // namespace torch::jit::detail
