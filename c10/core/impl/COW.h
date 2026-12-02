#pragma once

#include <c10/macros/Macros.h>
#include <c10/util/intrusive_ptr.h>

namespace c10 {
struct StorageImpl;
class DataPtr;
} // namespace c10

namespace c10::impl::cow {

// Creates a Copy-on-write (COW) clone of the given storage. This will also
// convert the given storage into a COW storage if it is not COW already.
//
// Converting the storage into a COW storage will not be successful if the
// storage's DataPtr has some context (`DataPtr::get_context()`) which is not
// equal to the data pointer (`DataPtr::get()`). In this case, a nullptr is
// returned.
C10_API c10::intrusive_ptr<StorageImpl> lazy_clone_storage(
    StorageImpl& storage);

// Check if a storage has a simple DataPtr with no abnormal context
C10_API bool has_simple_data_ptr(const c10::StorageImpl& storage);

// Check if a DataPtr is COW
C10_API bool is_cow_data_ptr(const c10::DataPtr& data_ptr);

// MaterializeFn for COW storages. Copies shared data on write.
C10_API void materialize_cow(StorageImpl* storage);

// Called on CUDA and XPU COW data-pointer access. Rejects completed references
// and access from a different graph capture.
C10_API void check_cow_read(const StorageImpl* storage);

// Record completion of this storage's current and retained CUDA or XPU COW
// uses on the current stream. First join all prior uses, including aliases and
// saved pointers, onto that stream. Requires exclusive host access to the
// storage and its aliases. Releases the retained reference; later access
// through a completed current reference is forbidden, including through saved
// pointers.
C10_API void record_done(StorageImpl& storage);

} // namespace c10::impl::cow
