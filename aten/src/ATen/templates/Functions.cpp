#include <array>

#include <ATen/Context.h>
#include <ATen/Functions.h>
#include <ATen/Utils.h>
#include <ATen/core/LegacyTypeDispatch.h>
#include <c10/core/Allocator.h>
#include <c10/core/StorageImpl.h>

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

   // Storage factories interpret a null DataPtr as an allocation request.
   // A non-owning context marks an explicitly supplied empty buffer instead.
   static char empty_buffer_context;
   std::optional<DataPtr> empty_data_ptr;
   if (data_ptr == nullptr) {
     empty_data_ptr = std::move(data_ptr);
     data_ptr = DataPtr{nullptr, &empty_buffer_context, detail::noopDelete, *device_};
   }

   Storage storage{c10::make_storage_impl(
       c10::StorageImpl::use_byte_size_t{},
       size_bytes,
       std::move(data_ptr),
       /*allocator=*/allocator_,
       /*resizable=*/resizeable_,
       device_)};

   // Remove our marker if the factory kept it unchanged. Preserve any DataPtr
   // replacement or context wrapping performed by a custom factory.
   if (empty_data_ptr) {
     const auto& storage_data_ptr =
         storage.unsafeGetStorageImpl()->_mutable_data_ptr_no_checks();
     if (storage_data_ptr.get() == nullptr &&
         storage_data_ptr.get_context() == &empty_buffer_context &&
         storage_data_ptr.get_deleter() == detail::noopDelete &&
         storage_data_ptr.device() == empty_data_ptr->device()) {
       storage.set_data_ptr_noswap(std::move(*empty_data_ptr));
     }
   }

   Tensor tensor = detail::make_tensor<TensorImpl>(
       std::move(storage), opts_.computeDispatchKey(), opts_.dtype());

  TensorImpl* tensor_impl = tensor.unsafeGetTensorImpl();
  if (strides_) {
    tensor_impl->set_sizes_and_strides(sizes_, *strides_);
  } else {
    tensor_impl->set_sizes_contiguous(sizes_);
  }
  if (storage_offset_) {
    tensor_impl->set_storage_offset(*storage_offset_);
  }

  tensor_impl->set_requires_grad(opts_.requires_grad());

  return tensor;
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

} // namespace at
