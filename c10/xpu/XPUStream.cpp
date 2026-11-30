#include <c10/util/CallOnce.h>
#include <c10/util/irange.h>
#include <c10/xpu/XPUException.h>
#include <c10/xpu/XPUStream.h>

#include <atomic>
#include <deque>
#include <vector>

namespace c10::xpu {
namespace {

// Global stream state and constants
DeviceIndex num_gpus = -1;
constexpr int kStreamsPerPoolBits = 5;
constexpr int kStreamsPerPool = 1 << kStreamsPerPoolBits;
constexpr int kStreamTypeBits = 3;

// The SYCL queue pools are lazily initialized when the first queue is requested
// for a device. The device flags track the initialization of each device based
// on queue type. When a queue is requested, the next queue in the pool to be
// returned in a round-robin fashion, see Note [Stream Management].
std::deque<std::array<
    std::array<c10::once_flag, kStreamsPerPool>,
    max_compile_time_stream_priorities>>
    stream_flags;

std::vector<std::array<
    std::array<std::unique_ptr<sycl::queue>, kStreamsPerPool>,
    max_compile_time_stream_priorities>>
    streams;
std::deque<
    std::array<std::atomic<uint32_t>, max_compile_time_stream_priorities>>
    priority_counters;

// NOLINTNEXTLINE(*c-arrays)
thread_local std::unique_ptr<StreamId[]> current_streams = nullptr;

/*
 * Note [StreamId assignment]
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~
 * How do we assign stream IDs?
 *
 * -- 55 bits --    -- 5 bits --     -- 3 bits --     -- 1 bit --
 *     zeros       StreamIdIndex     StreamIdType    Ext/native stream
 *                ignored for ext   ignored for ext
 *
 * Where StreamIdType:
 *  000 = low priority queue
 *  001 = normal priority queue
 *  010 = high priority queue
 *  111 = external queue
 *
 * For external stream, StreamID is a sycl::queue* pointer. This means that last
 * bit will always be 0. So when constructing StreamId for a native stream we
 * set last bit to 1 to distinguish between native and external streams. For
 * more details, see Note [External XPU Stream].
 *
 * StreamId is 64-bit, so we can just rely on regular promotion rules.
 * We rely on StreamIdIndex and StreamIdType being non-negative;
 */

/*
 * Note [XPU Stream priorities]
 * XPU stream priority levels are defined based on the following design
 * principles:
 *   1. Higher priority number indicates lower priority.
 *   2. The default priority, `normal`, corresponds to a priority number of 0.
 *   3. StreamIdType and priority number are inversely related.
 *
 * This relationship can be summarized as follows:
 * -- priority type --    -- priority number --    -- type number --
 *        low                     1                       0
 *       normal                   0                       1
 *        high                   -1                       2
 */

using StreamIdIndex = uint8_t;
enum class StreamIdType : uint8_t {
  // The higher the type number, the higher the priority for the native stream.
  LOW = 0x0,
  NORMAL = 0x1,
  HIGH = 0x2,
  // For an external stream, the last bit of StreamId is 0, whose priority is
  // queried at runtime.
  EXT = 0x7,
};

inline std::ostream& operator<<(std::ostream& stream, StreamIdType q) {
  switch (q) {
    case StreamIdType::LOW:
      return stream << "LOW";
    case StreamIdType::NORMAL:
      return stream << "NORMAL";
    case StreamIdType::HIGH:
      return stream << "HIGH";
    case StreamIdType::EXT:
      return stream << "EXT";
    default:
      break;
  }
  return stream << static_cast<int16_t>(q);
}

inline StreamIdType streamIdType(StreamId s) {
  // Externally allocated streams have their id being the sycl:queue* pointer.
  // So the last bit will be 0.
  if ((!(s & 1))) {
    return StreamIdType(StreamIdType::EXT);
  }
  int mask_for_type = (1 << kStreamTypeBits) - 1;
  auto st = static_cast<StreamIdType>((s >> 1) & mask_for_type);
  TORCH_CHECK(
      st == StreamIdType::NORMAL || st == StreamIdType::HIGH ||
          st == StreamIdType::LOW,
      "invalid StreamId: ",
      s);
  return st;
}

inline StreamIdIndex streamIdIndex(StreamId s) {
  return static_cast<StreamIdIndex>(
      (s >> (kStreamTypeBits + 1)) & ((1 << kStreamsPerPoolBits) - 1));
}

inline StreamId makeStreamId(StreamIdType st, StreamIdIndex si) {
  return (static_cast<StreamId>(si) << (kStreamTypeBits + 1)) |
      (static_cast<StreamId>(st) << 1) | 1;
}

void initGlobalStreamState() {
  num_gpus = c10::xpu::device_count();
  device_flags.resize(num_gpus);
  streams.resize(num_gpus);
  priority_counters.resize(num_gpus);
}

void initSingleStream(
    DeviceIndex device_index,
    StreamIdType st,
    StreamIdIndex si) {
  auto& stream = streams[device_index][static_cast<int>(st)][si];
  using namespace sycl::ext::oneapi::property;
  // Need to align with StreamIdType.
  static const std::vector<sycl::property_list> properties = {
      {sycl::property::queue::in_order(), queue::priority_low()},
      {sycl::property::queue::in_order(), queue::priority_normal()},
      {sycl::property::queue::in_order(), queue::priority_high()}};
  TORCH_CHECK(
      properties.size() == max_compile_time_stream_priorities,
      "The number of stream priorities should be equal to max_compile_time_stream_priorities");
  stream = std::make_unique<sycl::queue>(
      c10::xpu::get_device_context(),
      c10::xpu::get_raw_device(device_index),
      c10::xpu::asyncHandler,
      properties[static_cast<int>(st)]);
  const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
  if (interp) [[unlikely]] {
    (*interp)->trace_gpu_stream_creation(
        c10::kXPU, reinterpret_cast<uintptr_t>(stream.get()));
  }
}

// Creates the reserved SYCL queue pool based on stream type for the specified
// device. It should be call only once.
void initDeviceStreamState(DeviceIndex device, StreamIdType st) {
  using namespace sycl::ext::oneapi::property;
  // Need to align with StreamIdType.
  const std::vector<sycl::property_list> properties = {
      {sycl::property::queue::in_order(), queue::priority_low()},
      {sycl::property::queue::in_order(), queue::priority_normal()},
      {sycl::property::queue::in_order(), queue::priority_high()}};
  TORCH_CHECK(
      properties.size() == max_compile_time_stream_priorities,
      "The number of stream priorities should be equal to max_compile_time_stream_priorities");
  const int st_index = static_cast<int>(st);
  TORCH_CHECK(
      st_index < max_compile_time_stream_priorities,
      "Invalid stream type index: ",
      st_index);
  auto& context = c10::xpu::get_device_context();
  auto& raw_device = c10::xpu::get_raw_device(device);
  const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
  for (const auto i : c10::irange(kStreamsPerPool)) {
    auto& stream = streams[device][st_index][i];
    stream = std::make_unique<sycl::queue>(
        context, raw_device, c10::xpu::asyncHandler, properties[st_index]);
    if (interp) [[unlikely]] {
      (*interp)->trace_gpu_stream_creation(
          c10::kXPU, reinterpret_cast<uintptr_t>(stream.get()));
    }
  }
  priority_counters[device][st_index] = 0;
}

void initXPUStreamsOnce() {
  auto static init_flag [[maybe_unused]] = [] {
    initGlobalStreamState();
    return true;
  }();

  if (current_streams) {
    return;
  }

  // Inits current streams (thread local) to the last queue in the "normal
  // priority" queue pool. Note: the queue pool have not been initialized yet.
  // It will be initialized in initDeviceStreamState for the specified device.
  // NOLINTNEXTLINE(*c-arrays)
  current_streams = std::make_unique<StreamId[]>(num_gpus);
  for (const auto i : c10::irange(num_gpus)) {
    // Assigning the current stream to the last one in the pool can be
    // beneficial in certain scenarios, particularly when users initialize their
    // workload to perform computations with the current stream (the last one)
    // and utilize stream (the first one) from the pool for communication, it
    // allows for different streams to overlap in computation and communication.
    current_streams[i] =
        makeStreamId(StreamIdType::NORMAL, kStreamsPerPool - 1);
  }
}

uint32_t get_idx(std::atomic<uint32_t>& counter) {
  auto raw_idx = counter++;
  return raw_idx % kStreamsPerPool;
}

XPUStream XPUStreamForId(DeviceIndex device_index, StreamId stream_id) {
  return XPUStream(
      XPUStream::UNCHECKED,
      Stream(
          Stream::UNSAFE,
          c10::Device(DeviceType::XPU, device_index),
          stream_id));
}

} // anonymous namespace

int XPUStream::priority() const {
  StreamId stream_id = stream_.id();
  StreamIdType st = streamIdType(stream_id);
  if (st == StreamIdType::EXT) [[unlikely]] {
    // Query external stream priority
    using namespace sycl::ext::oneapi::property;
    if (queue().has_property<queue::priority_normal>()) {
      st = StreamIdType::NORMAL;
    } else if (queue().has_property<queue::priority_high>()) {
      st = StreamIdType::HIGH;
    } else if (queue().has_property<queue::priority_low>()) {
      st = StreamIdType::LOW;
    } else {
      // Default priority for SYCL queue is normal.
      st = StreamIdType::NORMAL;
    }
  }
  // See Note [XPU Stream priorities]
  return -static_cast<int>(st) + 1;
}

// See Note [StreamId assignment]
sycl::queue& XPUStream::queue() const {
  DeviceIndex device_index = stream_.device_index();
  StreamId stream_id = stream_.id();
  StreamIdType st = streamIdType(stream_id);
  StreamIdIndex si = streamIdIndex(stream_id);
  switch (st) {
    case StreamIdType::LOW:
    case StreamIdType::NORMAL:
    case StreamIdType::HIGH:
      // NOLINTNEXTLINE(performance-no-int-to-ptr)
      return *streams[device_index][static_cast<uint8_t>(st)][si];
    // See Note [External XPU Stream]
    case StreamIdType::EXT:
      // NOLINTNEXTLINE(performance-no-int-to-ptr)
      return *(reinterpret_cast<sycl::queue*>(stream_id));
    default:
      TORCH_CHECK(
          false,
          "Unrecognized stream ",
          stream_,
          " (I didn't recognize the stream type, ",
          st,
          ").",
          " Did you manufacture the StreamId yourself?  Don't do that;");
  }
}

// Returns a stream from the requested pool
// Note: The stream pools will be initialized if needed, at the first invocation
// to this function.
XPUStream getStreamFromPool(const int priority, DeviceIndex device) {
  initXPUStreamsOnce();
  if (device == -1) {
    device = c10::xpu::current_device();
  }
  check_device_index(device);
  // See Note [XPU Stream priorities]
  auto priority_idx =
      std::clamp(-priority + 1, 0, max_compile_time_stream_priorities - 1);
  const auto idx = get_idx(priority_counters[device][priority_idx]);
  auto id_type = static_cast<StreamIdType>(priority_idx);
  // Initializes the stream pool based on stream type (once)
  initSingleStream(device, id_type, idx);
  return XPUStreamForId(device, makeStreamId(id_type, idx));
}

XPUStream getStreamFromPool(const bool isHighPriority, DeviceIndex device) {
  initXPUStreamsOnce();
  // If isHighPriority is true, return the stream with the highest priority.
  // See Note [XPU Stream priorities]
  int priority = isHighPriority ? -max_compile_time_stream_priorities + 2 : 0;
  return getStreamFromPool(priority, device);
}

/*
 * Note [External XPU Stream]
 *
 * An external XPUStream is a wrapper around an external SYCL queue that was not
 * created by PyTorch. This design enables interoperability with other libraries
 * by allowing PyTorch to work seamlessly with SYCL queues created outside of
 * its control.
 *
 * Key design requirements include:
 *   1. Allowing retrieval of the its SYCL queue from the external XPUStream.
 *   2. Supporting conversion between an external XPUStream and a `c10::Stream`.
 *   3. Ensuring compatibility with the `get/setCurrentXPUStream` methods.
 *   4. Enabling memory caching allocation through the external XPUStream.
 *
 * To address requirements (1) and (2), we associate the external SYCL queue
 * pointer with the `stream_id`. It is the user's responsibility to ensure that
 * the referenced SYCL queue remains alive while the corresponding XPUStream, or
 * any c10::Stream derived from it, is in use.
 *
 * However, this approach introduces the following limitations:
 *
 *   1. Different SYCL queue pointers will result in distinct XPUStream
 * instances, even if the SYCL queues they dereference are equivalent.
 *   2. Memory blocks allocated by one external XPUStream CANNOT be reused by
 * other non-equivalent XPUStreams, even if they originate from the same SYCL
 * queue object.
 */

XPUStream getStreamFromExternal(
    sycl::queue* ext_queue,
    DeviceIndex device_index) {
  // The sycl::queue* will be the actual id

  TORCH_CHECK(ext_queue, "External sycl::queue* must not be a nullptr.");
  TORCH_CHECK(
      ext_queue->is_in_order(), "External SYCL queue must be in-order.");
  TORCH_CHECK(
      ext_queue->get_context() == c10::xpu::get_device_context(),
      "External SYCL queue must be created with the same context as the PyTorch XPU used.");
  TORCH_CHECK(
      ext_queue->get_device() == c10::xpu::get_raw_device(device_index),
      "External SYCL queue doesn't match the given device index.");
  StreamId stream_id = reinterpret_cast<StreamId>(ext_queue);
  TORCH_CHECK(
      !(stream_id & 1),
      "External sycl::queue* must have the last bit set to 0. ",
      "You can file an issue at https://github.com/pytorch/pytorch/issues to describe your use case.");
  return XPUStreamForId(device_index, stream_id);
}

// Note: The stream pools will be initialized if needed, at the first invocation
// to this function.
XPUStream getCurrentXPUStream(DeviceIndex device) {
  initXPUStreamsOnce();
  if (device == -1) {
    device = c10::xpu::current_device();
  }
  check_device_index(device);
  // Initializes the default type's stream pool (once)
  initDeviceStreamOnce(device, StreamIdType::NORMAL);
  return XPUStreamForId(device, current_streams[device]);
}

// Note: The stream pools will be initialized if needed, at the first invocation
// to this function.
void setCurrentXPUStream(XPUStream stream) {
  initXPUStreamsOnce();
  current_streams[stream.device_index()] = stream.id();
}

std::ostream& operator<<(std::ostream& stream, const XPUStream& s) {
  return stream << s.unwrap();
}

/*
 * Note [Synchronize Streams on Device]
 *
 * syncStreamsOnDevice waits for all work previously submitted to the SYCL
 * queues we manage on `device`. Two paths exist:
 *  1. Fast path (SYCL >= 2026.1 and device exposes `ext_oneapi_device_wait`):
 *     delegate to `device_synchronize`, which issues a single
 *     `ext_oneapi_wait_and_throw()` -- a true device-wide wait. SYCL < 2026.1
 *     is excluded because earlier runtimes could crash (release an invalid
 *     queue) when a device-wide wait interleaves with XPUGraph capture; see
 *     https://github.com/pytorch/pytorch/issues/187277.
 *     The fast path is limited to:
 *     On Windows, it additionally requires BMG and newer. See
 *     https://github.com/pytorch/pytorch/issues/197520.
 *     On Linux, it is unrestricted.
 *  2. Legacy path (otherwise): walk every reserved queue in each priority
 *     pool and `wait()` on it. This only drains queues we own; SYCL queues
 *     outside our pools are unaffected.
 */

// Note: The stream pools are lazily initialized on the legacy path; the fast
// path bypasses our pools entirely.
void syncStreamsOnDevice(DeviceIndex device) {
  if (device == -1) {
    device = c10::xpu::current_device();
  }
  check_device_index(device);

  // TODO: drop the legacy fallback below once a driver supporting
  // `ext_oneapi_device_wait` is widely deployed across all supported platforms.
  const auto& raw_device = c10::xpu::get_raw_device(device);
  bool use_device_wide_wait =
      raw_device.has(sycl::aspect::ext_oneapi_device_wait);

#ifdef _WIN32
  namespace syclex = sycl::ext::oneapi::experimental;
  use_device_wide_wait &=
      raw_device.get_info<syclex::info::device::architecture>() >=
      syclex::architecture::intel_gpu_bmg_g21;
#endif

  if (use_device_wide_wait) {
    c10::xpu::device_synchronize(device);
  } else {
    initXPUStreamsOnce();
    for (const auto p : c10::irange(max_compile_time_stream_priorities)) {
      if (!device_flags[device][p].test_once()) {
        continue;
      }
      // kStreamsPerPool (32) reserved queues per priority for each device.
      for (const auto i : c10::irange(kStreamsPerPool)) {
        streams[device][p][i]->wait();
      }
    }
    const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
    if (interp) [[unlikely]] {
      (*interp)->trace_gpu_device_synchronization(c10::kXPU);
    }
  }
}

} // namespace c10::xpu
