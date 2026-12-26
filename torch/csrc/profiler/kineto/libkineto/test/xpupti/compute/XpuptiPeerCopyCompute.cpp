/*
 * Copyright (C) Intel Corporation
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#define XPUPTI_COMPUTE_BUILDING
#include "XpuptiPeerCopyCompute.h"

#include <sycl/sycl.hpp>

#include <vector>

XPUPTI_COMPUTE_API bool CopyPeerToPeerOnXpu(std::size_t bytes, bool pull) {
  // Discrete Level Zero devices only: the profiler numbers Level Zero devices,
  // the OpenCL backend aborts on a peer access query, and an integrated GPU
  // may report peer access to a discrete one and still crash on the copy.
  auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
  std::erase_if(devices, [](const sycl::device& device) {
    return device.get_backend() != sycl::backend::ext_oneapi_level_zero ||
        device.has(sycl::aspect::ext_oneapi_is_integrated_gpu);
  });
  if (devices.size() < 2) {
    return false;
  }
  auto& src = devices[0];
  auto& dst = devices[1];
  auto& executor = pull ? dst : src;
  if (!executor.ext_oneapi_can_access_peer(pull ? src : dst)) {
    return false;
  }

  const sycl::context context({src, dst});
  sycl::queue queue(context, executor, sycl::property::queue::in_order());
  auto* srcPtr = sycl::malloc_device<char>(bytes, src, context);
  auto* dstPtr = sycl::malloc_device<char>(bytes, dst, context);
  queue.memcpy(dstPtr, srcPtr, bytes).wait_and_throw();
  sycl::free(srcPtr, context);
  sycl::free(dstPtr, context);
  return true;
}
