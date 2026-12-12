#include <gtest/gtest.h>

#include <ATen/ATen.h>
#include <ATen/DLConvertor.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>

#include <atomic>

using namespace at;

namespace {

class TestBlobTensorImpl : public c10::TensorImpl {
 public:
  using c10::TensorImpl::TensorImpl;
};

std::atomic<int> g_from_blob_calls{0};
std::atomic<int> g_to_blob_calls{0};
std::atomic<bool> g_to_blob_converts{false};

TensorBase make_blob_tensor(
    c10::Storage storage,
    IntArrayRef sizes,
    OptionalIntArrayRef strides,
    int64_t storage_offset,
    const TensorOptions& options) {
  TensorBase tensor = at::detail::make_tensor_base<TestBlobTensorImpl>(
      std::move(storage), options.computeDispatchKey(), options.dtype());
  auto* impl = tensor.unsafeGetTensorImpl();
  if (strides) {
    impl->set_sizes_and_strides(sizes, *strides);
  } else {
    impl->set_sizes_contiguous(sizes);
  }
  impl->set_storage_offset(storage_offset);
  impl->set_requires_grad(options.requires_grad());
  return tensor;
}

struct TestBlobHooks : PrivateUse1HooksInterface {
  bool isBuilt() const override {
    return true;
  }

  bool isAvailable() const override {
    return true;
  }

  TensorBase fromBlob(
      c10::DataPtr&& data_ptr,
      std::size_t size_bytes,
      IntArrayRef sizes,
      OptionalIntArrayRef strides,
      std::optional<int64_t> storage_offset,
      const TensorOptions& options,
      bool resizeable,
      c10::Allocator* allocator) const override {
    g_from_blob_calls++;
    c10::Storage storage{
        c10::Storage::use_byte_size_t{},
        size_bytes,
        std::move(data_ptr),
        allocator,
        resizeable};
    return make_blob_tensor(
        std::move(storage), sizes, strides, storage_offset.value_or(0), options);
  }

  // Stands in for a backend copying out of an internal layout: returns a new
  // TensorImpl over the same storage.
  TensorBase toBlob(const TensorBase& src) const override {
    g_to_blob_calls++;
    if (!g_to_blob_converts) {
      return src;
    }
    return make_blob_tensor(
        src.storage(),
        src.sizes(),
        src.strides(),
        src.storage_offset(),
        src.options());
  }
};

bool g_registered = [] {
  RegisterPrivateUse1HooksInterface(new TestBlobHooks());
  return true;
}();

Tensor privateuse1_from_blob(std::vector<float>& data) {
  Device device(kPrivateUse1, 0);
  return at::from_blob(
      data.data(),
      {2, 3},
      {4, 1},
      /*storage_offset=*/1,
      [](void*) {},
      TensorOptions().dtype(kFloat).device(device),
      device);
}

} // namespace

TEST(AcceleratorBlobHooks, CPUFromBlobDoesNotCallHooks) {
  ASSERT_TRUE(g_registered);
  int before = g_from_blob_calls;
  std::vector<float> data(6, 1.0f);
  Tensor tensor = at::from_blob(data.data(), {2, 3}, TensorOptions().dtype(kFloat));
  EXPECT_EQ(g_from_blob_calls, before);
  EXPECT_EQ(typeid(*tensor.unsafeGetTensorImpl()), typeid(c10::TensorImpl));
}

TEST(AcceleratorBlobHooks, FromBlobDispatchesToHooks) {
  int before = g_from_blob_calls;
  std::vector<float> data = {1, 2, 3, 4, 5, 6, 7, 8};
  Tensor tensor = privateuse1_from_blob(data);

  EXPECT_EQ(g_from_blob_calls, before + 1);
  EXPECT_EQ(typeid(*tensor.unsafeGetTensorImpl()), typeid(TestBlobTensorImpl));
  EXPECT_EQ(tensor.sizes(), IntArrayRef({2, 3}));
  EXPECT_EQ(tensor.strides(), IntArrayRef({4, 1}));
  EXPECT_EQ(tensor.storage_offset(), 1);
  EXPECT_EQ(tensor.device(), Device(kPrivateUse1, 0));
  EXPECT_EQ(tensor.const_data_ptr<float>()[0], 2.0f);
}

TEST(AcceleratorBlobHooks, DLPackRoundTripUsesBothHooks) {
  std::vector<float> data = {1, 2, 3, 4, 5, 6, 7, 8};
  Tensor tensor = privateuse1_from_blob(data);
  int to_before = g_to_blob_calls;
  int from_before = g_from_blob_calls;

  g_to_blob_converts = true;
  DLManagedTensorVersioned* dlm = toDLPackVersioned(tensor);
  g_to_blob_converts = false;
  EXPECT_EQ(g_to_blob_calls, to_before + 1);
  EXPECT_EQ(dlm->dl_tensor.data, tensor.const_data_ptr());

  Tensor imported = fromDLPackVersioned(dlm);
  EXPECT_EQ(g_from_blob_calls, from_before + 1);
  EXPECT_EQ(typeid(*imported.unsafeGetTensorImpl()), typeid(TestBlobTensorImpl));
  EXPECT_EQ(imported.sizes(), tensor.sizes());
  EXPECT_EQ(imported.strides(), tensor.strides());
  EXPECT_EQ(imported.const_data_ptr<float>()[0], 2.0f);
}

TEST(AcceleratorBlobHooks, NonOwningExportRejectsConvertedTensor) {
  std::vector<float> data = {1, 2, 3, 4, 5, 6, 7, 8};
  Tensor tensor = privateuse1_from_blob(data);
  DLTensor out{};

  toDLPackNonOwning(tensor, &out, /*read_only=*/false);
  EXPECT_EQ(out.data, tensor.const_data_ptr());

  g_to_blob_converts = true;
  EXPECT_THROW(toDLPackNonOwning(tensor, &out, /*read_only=*/false), c10::Error);
  g_to_blob_converts = false;
}
