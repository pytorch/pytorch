#include <gtest/gtest.h>

#include <ATen/ATen.h>
#include <ATen/DLConvertor.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>

using namespace at;

namespace {

// Registers hooks for other reasons but keeps the fromBlob()/toBlob()
// defaults. Its own binary, since PrivateUse1 hooks register once per process.
struct HooksWithoutBlobOverrides : PrivateUse1HooksInterface {
  bool isBuilt() const override {
    return true;
  }

  bool isAvailable() const override {
    return true;
  }
};

void expect_generic_from_blob_and_export() {
  std::vector<float> data = {1, 2, 3, 4};
  Device device(kPrivateUse1, 0);
  Tensor tensor = at::from_blob(
      data.data(),
      {2, 2},
      [](void*) {},
      TensorOptions().dtype(kFloat).device(device),
      device);
  EXPECT_EQ(typeid(*tensor.unsafeGetTensorImpl()), typeid(c10::TensorImpl));
  EXPECT_EQ(tensor.sizes(), IntArrayRef({2, 2}));
  EXPECT_EQ(tensor.device(), device);

  DLManagedTensorVersioned* dlm = toDLPackVersioned(tensor);
  EXPECT_EQ(dlm->dl_tensor.data, data.data());
  dlm->deleter(dlm);

  DLTensor out{};
  toDLPackNonOwning(tensor, &out, /*read_only=*/true);
  EXPECT_EQ(out.data, data.data());
}

} // namespace

TEST(AcceleratorBlobHooksDefault, GenericPathWithAndWithoutRegisteredHooks) {
  ASSERT_FALSE(isPrivateUse1HooksRegistered());
  expect_generic_from_blob_and_export();

  RegisterPrivateUse1HooksInterface(new HooksWithoutBlobOverrides());
  ASSERT_TRUE(isPrivateUse1HooksRegistered());
  expect_generic_from_blob_and_export();
}
