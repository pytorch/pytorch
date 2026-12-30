/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <array>
#include <set>
#include <string>

namespace libkineto {

// Note : All activity types are not enabled by default. Please add them
// at correct position in the enum
enum class ActivityType {
  // Activity types enabled by default
  CPU_OP = 0, // cpu side ops
  USER_ANNOTATION = 1,
  GPU_USER_ANNOTATION = 2,
  GPU_MEMCPY = 3,
  GPU_MEMSET = 4,
  CONCURRENT_KERNEL = 5, // on-device kernels
  EXTERNAL_CORRELATION = 6,
  CUDA_RUNTIME = 7, // host side cuda runtime events
  CUDA_DRIVER = 8, // host side cuda driver events
  CPU_INSTANT_EVENT = 9, // host side point-like events
  PYTHON_FUNCTION = 10,
  OVERHEAD = 11, // CUPTI induced overhead events sampled from its overhead API.
  MTIA_RUNTIME = 12, // host side MTIA runtime events
  MTIA_CCP_EVENTS = 13, // MTIA ondevice CCP events
  MTIA_INSIGHT = 14, // MTIA Insight Events
  CUDA_SYNC = 15, // synchronization events between runtime and kernels
  CUDA_EVENT = 16, // CUDA event activities (cudaEventRecord, etc.)
  MTIA_COUNTERS = 17, // MTIA hardware counter events (HBM, cache, DPE, SFU)

  // Optional Activity types
  GLOW_RUNTIME = 18, // host side glow runtime events
  // Reserved and no longer produced: the CUPTI range profiler that emitted this
  // activity was removed. The value stays fixed so existing traces and other
  // tools that share this serialized integer keep deserializing correctly.
  CUDA_PROFILER_RANGE = 19,
  HPU_OP = 20, // HPU host side runtime event
  XPU_RUNTIME = 21, // host side xpu runtime events
  XPU_DRIVER = 22, // host side xpu driver events
  COLLECTIVE_COMM = 23, // collective communication

  // PRIVATEUSE1 Activity types are used for custom backends.
  // The corresponding device type is `DeviceType::PrivateUse1` in PyTorch.
  PRIVATEUSE1_RUNTIME = 24, // host side privateUse1 runtime events
  PRIVATEUSE1_DRIVER = 25, // host side privateUse1 driver events

  XPU_SCOPE_PROFILER = 26, // XPUPTI Profiler scope for performance metrics
  XPU_SYNC = 27, // XPU synchronization events
  HARDWARE_COUNTERS =
      28, // hardware performance counter samples. Only used by CUDA right now.

  ENUM_COUNT =
      29, // This is to add buffer and not used for any profiling logic. Add
  // your new type before it.
  OPTIONAL_ACTIVITY_TYPE_START = GLOW_RUNTIME,
};

// Return an array of all activity types except COUNT
constexpr int activityTypeCount = (int)ActivityType::ENUM_COUNT;
constexpr int defaultActivityTypeCount =
    (int)ActivityType::OPTIONAL_ACTIVITY_TYPE_START;

// These definitions are not part of the public Kineto API. They are inlined
// here because some build configurations include this header
// without linking libkineto, and toString() must resolve at compile time.
struct _ActivityTypeName {
  const char* name;
  ActivityType type;
};

inline constexpr std::array<_ActivityTypeName, activityTypeCount + 1>
    _activityTypeNames{{
        {.name = "cpu_op", .type = ActivityType::CPU_OP},
        {.name = "user_annotation", .type = ActivityType::USER_ANNOTATION},
        {.name = "gpu_user_annotation",
         .type = ActivityType::GPU_USER_ANNOTATION},
        {.name = "gpu_memcpy", .type = ActivityType::GPU_MEMCPY},
        {.name = "gpu_memset", .type = ActivityType::GPU_MEMSET},
        {.name = "kernel", .type = ActivityType::CONCURRENT_KERNEL},
        {.name = "external_correlation",
         .type = ActivityType::EXTERNAL_CORRELATION},
        {.name = "cuda_runtime", .type = ActivityType::CUDA_RUNTIME},
        {.name = "cuda_driver", .type = ActivityType::CUDA_DRIVER},
        {.name = "cpu_instant_event", .type = ActivityType::CPU_INSTANT_EVENT},
        {.name = "python_function", .type = ActivityType::PYTHON_FUNCTION},
        {.name = "overhead", .type = ActivityType::OVERHEAD},
        {.name = "mtia_runtime", .type = ActivityType::MTIA_RUNTIME},
        {.name = "mtia_ccp_events", .type = ActivityType::MTIA_CCP_EVENTS},
        {.name = "mtia_insight", .type = ActivityType::MTIA_INSIGHT},
        {.name = "cuda_sync", .type = ActivityType::CUDA_SYNC},
        {.name = "cuda_event", .type = ActivityType::CUDA_EVENT},
        {.name = "mtia_counters", .type = ActivityType::MTIA_COUNTERS},
        {.name = "glow_runtime", .type = ActivityType::GLOW_RUNTIME},
        {.name = "cuda_profiler_range",
         .type = ActivityType::CUDA_PROFILER_RANGE},
        {.name = "hpu_op", .type = ActivityType::HPU_OP},
        {.name = "xpu_runtime", .type = ActivityType::XPU_RUNTIME},
        {.name = "xpu_driver", .type = ActivityType::XPU_DRIVER},
        {.name = "collective_comm", .type = ActivityType::COLLECTIVE_COMM},
        {.name = "privateuse1_runtime",
         .type = ActivityType::PRIVATEUSE1_RUNTIME},
        {.name = "privateuse1_driver",
         .type = ActivityType::PRIVATEUSE1_DRIVER},
        {.name = "xpu_scope_profiler",
         .type = ActivityType::XPU_SCOPE_PROFILER},
        {.name = "xpu_sync", .type = ActivityType::XPU_SYNC},
        {.name = "hardware_counters", .type = ActivityType::HARDWARE_COUNTERS},
        {.name = "ENUM_COUNT", .type = ActivityType::ENUM_COUNT},
    }};

inline const char* toString(ActivityType t) {
  return _activityTypeNames[static_cast<int>(t)].name;
}

ActivityType toActivityType(const std::string& str);

std::array<ActivityType, activityTypeCount> activityTypes();
std::array<ActivityType, defaultActivityTypeCount> defaultActivityTypes();

} // namespace libkineto
