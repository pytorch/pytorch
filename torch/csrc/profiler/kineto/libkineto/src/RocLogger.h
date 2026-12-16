/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <atomic>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include <hip/hip_runtime_api.h>

namespace libkineto {
class RocprofActivityApi;
}

typedef uint64_t timestamp_t;

[[maybe_unused]] static timestamp_t timespec_to_ns(const timespec& time) {
  return (static_cast<timestamp_t>(time.tv_sec) * 1000000000) + time.tv_nsec;
}

namespace RocLogger {
enum CorrelationDomain {
  begin,
  Default = begin,
  Domain0 = begin,
  Domain1,
  end,
  size = end
};

// The HIP memset or memcpy API call a GPU row implements: a fill/copy kernel
// the runtime dispatched for it (rocclr), or an SDMA copy.
enum RuntimeInternalApi : uint32_t {
  RuntimeInternalNone = 0,
  RuntimeInternalMemset = 1,
  RuntimeInternalMemcpy = 2,
};
} // namespace RocLogger

class ApiIdList {
 public:
  ApiIdList();
  virtual ~ApiIdList() {}
  bool invertMode() {
    return invert_;
  }
  void setInvertMode(bool invert) {
    invert_ = invert;
  }
  void add(const std::string& apiName);
  void remove(const std::string& apiName);
  bool loadUserPrefs();

  // Map api string to cnid enum
  virtual uint32_t mapName(const std::string& apiName) = 0;

  bool contains(uint32_t apiId);
  const std::unordered_map<uint32_t, uint32_t>& filterList() {
    return filter_;
  }

 private:
  std::unordered_map<uint32_t, uint32_t> filter_;
  bool invert_;
};

typedef enum {
  ROCTRACER_ACTIVITY_DEFAULT = 0,
  ROCTRACER_ACTIVITY_KERNEL,
  ROCTRACER_ACTIVITY_COPY,
  ROCTRACER_ACTIVITY_MALLOC,
  ROCTRACER_ACTIVITY_ASYNC,
  ROCTRACER_ACTIVITY_MEMSET,
  ROCTRACER_ACTIVITY_NONE
} rocprof_activity_types;

struct rocprofBase {
  rocprofBase(
      uint64_t id,
      uint32_t domain,
      uint64_t begin,
      uint64_t end,
      rocprof_activity_types type = ROCTRACER_ACTIVITY_NONE)
      : id(id), begin(begin), end(end), domain(domain), type(type) {}
  uint64_t id; // correlation_id
  uint64_t begin;
  uint64_t end;
  // Tracing domain/kind. Actual type depends on the code path:
  // - rocprofiler-sdk callbacks: rocprofiler_callback_tracing_kind_t
  // - rocprofiler-sdk buffer tracing (rocprofAsyncRow):
  // rocprofiler_buffer_tracing_kind_t
  // - roctracer fallback: activity_domain_t
  uint32_t domain;
  rocprof_activity_types type;
};

struct rocprofRow : public rocprofBase {
  rocprofRow(
      uint64_t id,
      uint32_t domain,
      uint32_t cid,
      uint32_t pid,
      uint32_t tid,
      uint64_t begin,
      uint64_t end,
      rocprof_activity_types type = ROCTRACER_ACTIVITY_DEFAULT)
      : rocprofBase(id, domain, begin, end, type),
        cid(cid),
        pid(pid),
        tid(tid) {}
  uint32_t cid;
  uint32_t pid;
  uint32_t tid;
};

struct rocprofKernelRow : public rocprofRow {
  rocprofKernelRow(
      uint64_t id,
      uint32_t domain,
      uint32_t cid,
      uint32_t pid,
      uint32_t tid,
      uint64_t begin,
      uint64_t end,
      const std::string* kernelName,
      unsigned int gx,
      unsigned int gy,
      unsigned int gz,
      unsigned int wx,
      unsigned int wy,
      unsigned int wz,
      size_t gss,
      hipStream_t stream,
      rocprof_activity_types type = ROCTRACER_ACTIVITY_KERNEL)
      : rocprofRow(id, domain, cid, pid, tid, begin, end, type),
        kernelName(kernelName),
        gridX(gx),
        gridY(gy),
        gridZ(gz),
        workgroupX(wx),
        workgroupY(wy),
        workgroupZ(wz),
        groupSegmentSize(gss),
        stream(stream) {}
  // Demangled name of the launched kernel, resolved when the launch was
  // recorded; null if unknown. Not owned: points at a string that lives for
  // the rest of the process, so it stays valid however long the row is kept.
  // Raw HIP handles (hipFunction_t, host function pointer) are deliberately
  // not stored: the runtime may free them before the trace is exported.
  const std::string* kernelName;
  unsigned int gridX;
  unsigned int gridY;
  unsigned int gridZ;
  unsigned int workgroupX;
  unsigned int workgroupY;
  unsigned int workgroupZ;
  size_t groupSegmentSize;
  hipStream_t stream;
};

struct rocprofCopyRow : public rocprofRow {
  rocprofCopyRow(
      uint64_t id,
      uint32_t domain,
      uint32_t cid,
      uint32_t pid,
      uint32_t tid,
      uint64_t begin,
      uint64_t end,
      const void* src,
      const void* dst,
      size_t size,
      hipMemcpyKind kind,
      hipStream_t stream,
      rocprof_activity_types type = ROCTRACER_ACTIVITY_COPY)
      : rocprofRow(id, domain, cid, pid, tid, begin, end, type),
        src(src),
        dst(dst),
        size(size),
        kind(kind),
        stream(stream) {}
  const void* src;
  const void* dst;
  size_t size;
  hipMemcpyKind kind;
  hipStream_t stream;
};

struct rocprofMallocRow : public rocprofRow {
  rocprofMallocRow(
      uint64_t id,
      uint32_t domain,
      uint32_t cid,
      uint32_t pid,
      uint32_t tid,
      uint64_t begin,
      uint64_t end,
      const void* ptr,
      size_t size,
      rocprof_activity_types type = ROCTRACER_ACTIVITY_MALLOC)
      : rocprofRow(id, domain, cid, pid, tid, begin, end, type),
        ptr(ptr),
        size(size) {}
  const void* ptr;
  size_t size;
};

// A HIP memset API call.  Its correlation id identifies the fill kernels the
// runtime dispatches for it; their bytes and stream come from here.
struct rocprofMemsetRow : public rocprofRow {
  rocprofMemsetRow(
      uint64_t id,
      uint32_t domain,
      uint32_t cid,
      uint32_t pid,
      uint32_t tid,
      uint64_t begin,
      uint64_t end,
      size_t size,
      hipStream_t stream,
      rocprof_activity_types type = ROCTRACER_ACTIVITY_MEMSET)
      : rocprofRow(id, domain, cid, pid, tid, begin, end, type),
        size(size),
        stream(stream) {}
  size_t size;
  hipStream_t stream;
};

struct rocprofAsyncRow : public rocprofBase {
  rocprofAsyncRow(
      uint64_t id,
      uint32_t domain,
      uint32_t kind,
      uint32_t op,
      int device,
      uint64_t queue,
      uint64_t begin,
      uint64_t end,
      const std::string& kernelName,
      rocprof_activity_types type = ROCTRACER_ACTIVITY_ASYNC)
      : rocprofBase(id, domain, begin, end, type),
        kind(kind),
        op(op),
        device(device),
        queue(queue),
        kernelName(kernelName) {}
  uint32_t kind;
  uint32_t op;
  int device;
  uint64_t queue;
  uint64_t stream{0};
  std::string kernelName;
  // Launch dimensions, captured from the kernel dispatch record itself.
  // grid: number of workgroups, workgroup: threads per workgroup.
  uint32_t gridX{0};
  uint32_t gridY{0};
  uint32_t gridZ{0};
  uint32_t workgroupX{0};
  uint32_t workgroupY{0};
  uint32_t workgroupZ{0};
  // Set when this row implements a HIP memset or memcpy API call.  A kernel
  // dispatch is then reported under the API the user called (CUPTI parity)
  // instead of as a user kernel; for a memcpy, its op holds a
  // ROCPROFILER_MEMORY_COPY_* direction instead of a kernel dispatch
  // operation.
  RocLogger::RuntimeInternalApi internalApi{RocLogger::RuntimeInternalNone};
  // The API call's byte count, on one of its GPU rows only.
  size_t internalBytes{0};
  // The API call has several GPU rows.
  bool internalSplit{false};
};
