#include <array>

#include <ATen/DeviceAccelerator.h>
#include <ATen/Functions.h>
#include <ATen/Utils.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <c10/core/Allocator.h>

namespace at {

Tensor TensorMaker::make_tensor() {
   AutoDispatchBelowADInplaceOrView guard{}; // TODO: Remove.
   tracer::impl::NoTracerDispatchMode tracer_guard{};

   check_size_nonnegative(sizes_);

   TORCH_CHECK_VALUE(
       !deleter_ || !ctx_,
       "The deleter and context arguments are mutually exclusive.");

   if (device_ == std::nullopt) {
     device_ = globalContext().getDeviceFromPtr(data_, opts_.device().type());
   }

   if (opts_.device().has_index()) {
     // clang-format off
     TORCH_CHECK_VALUE(
         opts_.device() == *device_,
         "Specified device ", opts_.device(), " does not match device of data ", *device_);
     // clang-format on
   }

   std::size_t size_bytes = computeStorageSize();

   DataPtr data_ptr{};
   if (deleter_) {
     data_ptr = makeDataPtrFromDeleter();
   } else {
     data_ptr = makeDataPtrFromContext();
   }

   TORCH_CHECK(!resizeable_ || allocator_ != nullptr, "Must specify an allocator with allocator() if you want to use resizeable_storage()");

   // An unregistered PrivateUse1 backend has no hooks to ask, so it keeps the generic path.
   const auto device_type = device_->type();
   if (at::accelerator::isAccelerator(device_type) &&
       (device_type != kPrivateUse1 || at::isPrivateUse1HooksRegistered())) {
     return Tensor(globalContext().getAcceleratorHooksInterface(device_type).fromBlob(
         std::move(data_ptr), size_bytes, sizes_, strides_, storage_offset_, opts_, resizeable_, allocator_));
   }
   return Tensor(detail::make_tensor_from_blob(
       std::move(data_ptr), size_bytes, sizes_, strides_, storage_offset_, opts_, resizeable_, allocator_));
 }

 std::size_t TensorMaker::computeStorageSize() const {
   std::size_t itemsize = opts_.dtype().itemsize();

   if (strides_) {
     auto storage_size = detail::computeStorageNbytes(sizes_, *strides_, itemsize);
     if (storage_offset_) {
       storage_size += storage_offset_.value() * itemsize;
     }
     return storage_size;
   }

   std::size_t size = 1;
   for (std::int64_t s : sizes_) {
     size *= static_cast<std::size_t>(s);
   }
   auto storage_size = size * itemsize;
   if (storage_offset_) {
     storage_size += storage_offset_.value() * itemsize;
   }
   return storage_size;
 }

 inline DataPtr TensorMaker::makeDataPtrFromDeleter() noexcept {
   return InefficientStdFunctionContext::makeDataPtr(data_, std::move(deleter_), *device_);
 }

 inline DataPtr TensorMaker::makeDataPtrFromContext() noexcept {
   return DataPtr{data_, ctx_.release(), ctx_.get_deleter(), *device_};
 }

 IntArrayRef TensorMaker::makeTempSizes() const noexcept {
   static std::int64_t zeros[5] = {0, 0, 0, 0, 0};
   if (opts_.has_memory_format()) {
     MemoryFormat format = *opts_.memory_format_opt();
     if (format == MemoryFormat::ChannelsLast) {
       return IntArrayRef(zeros, 4);
     }
     if (format == MemoryFormat::ChannelsLast3d) {
       return IntArrayRef(zeros, 5);
     }
   }
   return IntArrayRef(zeros, 1);
 }

namespace detail {

TensorBase make_tensor_from_blob(
    DataPtr&& data_ptr,
    std::size_t size_bytes,
    IntArrayRef sizes,
    OptionalIntArrayRef strides,
    std::optional<int64_t> storage_offset,
    const TensorOptions& options,
    bool resizeable,
    Allocator* allocator) {
  Storage storage{Storage::use_byte_size_t{}, size_bytes, std::move(data_ptr), allocator, resizeable};

  TensorBase tensor = make_tensor_base<TensorImpl>(
      std::move(storage), options.computeDispatchKey(), options.dtype());

  TensorImpl* tensor_impl = tensor.unsafeGetTensorImpl();
  if (strides) {
    tensor_impl->set_sizes_and_strides(sizes, *strides);
  } else {
    tensor_impl->set_sizes_contiguous(sizes);
  }
  if (storage_offset) {
    tensor_impl->set_storage_offset(*storage_offset);
  }

  tensor_impl->set_requires_grad(options.requires_grad());

  return tensor;
}

} // namespace detail

} // namespace at
