/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cupti.h>
#include <mutex>
#include "CuptiActivity.h"
#include "CuptiActivityApi.h"
#include "GenericActivityProfiler.h"

namespace KINETO_NAMESPACE {

class CuptiActivityProfiler : public GenericActivityProfiler {
 public:
  CuptiActivityProfiler(CuptiActivityApi& cupti, bool hasDeviceToTrace);
  CuptiActivityProfiler(const CuptiActivityProfiler&) = delete;
  CuptiActivityProfiler& operator=(const CuptiActivityProfiler&) = delete;
  CuptiActivityProfiler(CuptiActivityProfiler&&) = delete;
  CuptiActivityProfiler& operator=(CuptiActivityProfiler&&) = delete;
  ~CuptiActivityProfiler() override = default;

 protected:
  // Holds CUPTI for the trace. Returns false only if CUPTI was still
  // finalizing or resubscribing on another thread after the wait limit of
  // CuptiActivityApi::acquire(). Returns true if CUPTI is held, and also if
  // CUPTI is missing or this is a forked child, where nothing is held.
  bool acquireGpuTracing() override;
  void releaseGpuTracing() override;
  void setMaxGpuBufferSize(int64_t size) override;
  void enableGpuTracing() override;
  void disableGpuTracing() override;
  void clearGpuActivities() override;
  bool isGpuCollectionStopped() const override;
  void processGpuActivities(ActivityLogger& logger) override;
  void synchronizeGpuDevice() override;
  void pushCorrelationIdImpl(uint64_t id, CorrelationFlowType type) override;
  void popCorrelationIdImpl(CorrelationFlowType type) override;
  void onResetTraceData() override;
  void onFinalizeTrace(const Config& config, ActivityLogger& logger) override;

 private:
  void buildProcessingState(CuptiActivityBufferMap& buffers);
  // Process generic CUPTI activity
  void handleCuptiActivity(
      const CUpti_Activity* record,
      ActivityLogger* logger);
  // Process specific GPU activity types
  void handleCorrelationActivity(
      const CUpti_ActivityExternalCorrelation* correlation);
  void handleRuntimeActivity(
      const CUpti_ActivityAPI* activity,
      ActivityLogger* logger);
  void handleDriverActivity(
      const CUpti_ActivityAPI* activity,
      ActivityLogger* logger);
  void handleOverheadActivity(
      const CUpti_ActivityOverhead* activity,
      ActivityLogger* logger);
  void handleCudaEventActivity(
      const CUpti_ActivityCudaEventType* activity,
      ActivityLogger* logger);
  void handleCudaSyncActivity(
      const CUpti_ActivitySynchronization* activity,
      ActivityLogger* logger);
  template <class T>
  void handleGpuActivity(const T* act, ActivityLogger* logger);
  void logDeferredEvents();
  void recordGpuVersions(uint32_t cuptiVersion);

  // Defer the CUDA/CUPTI probe until tracing starts, after any worker fork.
  // Cache the result because an unavailable backend stays CPU-only.
  std::once_flag cuptiInitializationOnce_;
  // False if CUPTI cannot trace. True only means that nothing has ruled it out
  // yet: enableGpuTracing() clears it if CUPTI does not support the GPU.
  bool cuptiAvailable_{false};

  // Calls to CUPTI is encapsulated behind this interface
  CuptiActivityApi& cupti_;
};

} // namespace KINETO_NAMESPACE
