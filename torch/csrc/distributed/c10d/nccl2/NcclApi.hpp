// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#ifdef USE_C10D_NCCL

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>

#include <nccl.h>

#include <torch/csrc/distributed/c10d/Types.hpp>

// NCCL_SHRINK_ABORT was introduced in NCCL 2.27 alongside ncclCommShrink.
// Define a fallback so dependents compile against older NCCL headers; the
// commShrink wrapper in NcclApi.cpp is itself version-guarded and returns
// ncclInvalidUsage on older NCCL, so the value is never read at runtime.
#if NCCL_VERSION_CODE < NCCL_VERSION(2, 27, 0) && !defined(NCCL_SHRINK_ABORT)
#define NCCL_SHRINK_ABORT 0x01
#endif

// ncclCommSuspend/ncclCommResume/ncclCommMemStats (memory offload) landed in
// NCCL 2.29.7. NCCL_SUSPEND_MEM is the only suspend flag; define a fallback so
// callers compile against older headers -- the wrappers return ncclInvalidUsage
// there, so the value is never read at runtime.
#ifndef NCCL_SUSPEND_MEM
#define NCCL_SUSPEND_MEM 0x01
#endif

// ncclWindow_t was introduced in NCCL 2.27; the window/RMA APIs
// (ncclCommWindowRegister, ncclWinGetUserPtr, ncclPutSignal, ncclSignal,
// ncclWaitSignal) only landed in 2.29+. Provide an opaque alias on older
// headers so the NcclApi interface can be declared unconditionally -- the
// wrapper implementations return ncclInvalidUsage on older NCCL and
// TorchCommNCCLWindow throws at construction.
#if NCCL_VERSION_CODE < NCCL_VERSION(2, 27, 0)
typedef struct ncclWindow_vidmem* ncclWindow_t;
#endif

#ifndef NCCL_WIN_COLL_SYMMETRIC
#define NCCL_WIN_COLL_SYMMETRIC 0x01
#endif

// ncclCommRevoke, which reconfigure depends on, landed in NCCL 2.28. RCCL
// exports it from 2.30.4, but before 2.30.7 a nonblocking init with a missing
// rank blocks instead of returning ncclInProgress, so reconfigure cannot honor
// its timeout there.
#if (defined(USE_ROCM) && NCCL_VERSION_CODE >= NCCL_VERSION(2, 30, 7)) || \
    (!defined(USE_ROCM) && NCCL_VERSION_CODE >= NCCL_VERSION(2, 28, 0))
#define NCCL_HAS_COMM_REVOKE
#endif

namespace c10d::nccl2 {

struct MaterializedCollectiveConfig {
  const void* data = nullptr;
  // Keeps the native config and its strings alive while NCCL uses them.
  std::shared_ptr<const void> owner;
};

TORCH_API MaterializedCollectiveConfig
materializeCollConfig(const OptionalCollectiveConfig& config);

/**
 * Abstract interface for NCCL API operations.
 * This allows for dependency injection and testing by providing
 * a way to override NCCL API calls.
 *
 * Each method wraps the corresponding NCCL function (e.g. allReduce ->
 * ncclAllReduce; exceptions are noted per method). The comments below are a
 * subset of the upstream NCCL docs, adjusted for differences in this interface.
 * Read the upstream docs for full semantics before relying on behavior not
 * described here:
 * https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api.html
 *
 * Scope tags:
 *   Collective: every rank of the communicator must call it.
 *   Intra-node collective: every rank of the communicator on the same node
 *     must call it.
 *   Point-to-point: the peer must post the matching call.
 *   One-sided: only the caller issues it; the peer does not post a match.
 *   Local: no communication with other ranks. Upstream states this only for
 *     groupStart and commWindowDeregister; other Local tags are inferred.
 *   Methods without a tag have no scope documented upstream.
 *
 * General rules (upstream "Thread Safety", "Communicators", "Groups"):
 * - NCCL is not thread-safe but is reentrant. Do not issue operations in
 *   parallel on the same communicator, on separate communicators that use
 *   the same device, or on a parent and a child created with splitShare.
 *   All operations in a group must be issued by one thread.
 * - DefaultNcclApi holds a per-instance mutex for the duration of each NCCL
 *   call (except setEncryptionPsk). It does not cover other NcclApi
 *   instances or direct NCCL calls. Because a blocking call holds the mutex,
 *   commAbort/commGetAsyncError from another thread on the same instance
 *   wait for it, and blocking calls that depend on each other (e.g. inits of
 *   two ranks of one communicator) deadlock if issued from two threads on
 *   one instance. commDestroy may block unless the communicator state is
 *   ncclSuccess, even for nonblocking communicators.
 * - Collectives and p2p operations must be issued in the same order on all
 *   ranks. Using multiple communicators per device requires serializing
 *   their operations into a consistent global order. With
 *   NCCL_LAUNCH_ORDER_IMPLICIT enabled (off by default) this order follows
 *   host launch order instead, so host launch order must match on all
 *   devices; operations on enabled communicators must not overlap with
 *   operations on non-enabled ones.
 * - A thread managing multiple devices must use groupStart/groupEnd, since
 *   each NCCL call may block waiting for other ranks.
 * - Outside a group, stream operations return once enqueued on the stream,
 *   not when complete.
 *   Errors may be reported later via commGetAsyncError.
 * - Nonblocking communicators (config->blocking = 0; blocking is default):
 *   if any call returns ncclInProgress, poll commGetAsyncError on the
 *   communicators involved until ncclSuccess before calling another NCCL
 *   function or launching CUDA kernels on streams NCCL uses. commAbort may
 *   be called at any point.
 * - ncclInvalidArgument means the call had no effect and the communicator
 *   still works; inside a group it is returned by that call, not by
 *   groupEnd. Other errors (ncclUnhandledCudaError, ncclSystemError,
 *   ncclInternalError, ncclInvalidUsage) are fatal unless noted per method:
 *   commAbort the
 *   communicator and re-create it. Errors from groupEnd apply to all
 *   operations in the group; commAbort every communicator in the group.
 * - CUDA graphs: whether a launch is captured must be uniform across the
 *   participating ranks, and launching a graph containing NCCL operations
 *   is collective. Graphs with multiple communicators must be captured and
 *   launched in a globally consistent order. Multiple GPUs per process with
 *   graphs may deadlock.
 *
 * Version fallbacks: when a feature is unavailable in the NCCL headers at
 * build time (per-method notes; also config collectives below 2.31,
 * setEncryptionPsk on ROCm), the wrapper returns ncclInvalidUsage without
 * calling NCCL. The communicator has not failed, but callers cannot tell
 * this apart from NCCL's ncclInvalidUsage, so check the NCCL version or
 * capability before calling instead of handling the error.
 * commRegister, commDeregister, memAlloc and memFree throw on NCCL < 2.19.
 */
class NcclApi {
 public:
  virtual ~NcclApi() = default;

  // Error handling

  // Local. Human-readable string for the error code.
  virtual std::string_view getErrorString(ncclResult_t result) = 0;
  // Local. Human-readable message for the last error that occurred in NCCL.
  // The error is not cleared, and the message may be unrelated to the
  // current call (e.g. from earlier asynchronous operations). Empty on NCCL <
  // 2.18.
  virtual std::string getLastError(ncclComm_t comm) = 0;

  // Unique ID generation

  // Local. Generates an id for commInitRankConfig. Call it once per new
  // communicator (on one rank) and distribute the id to all ranks before they
  // call commInitRankConfig.
  [[nodiscard]] virtual ncclResult_t getUniqueId(ncclUniqueId* uniqueId) = 0;

  // Communicator management

  // Collective (over the nranks ranks using commId). Creates a communicator.
  // rank must be in [0, nranks) and unique. The CUDA device for the rank
  // must be set before calling. This call synchronizes with the other ranks,
  // so it must be called from different threads/processes or inside
  // groupStart/groupEnd. A null config uses defaults; a non-null config
  // must be initialized with NCCL_CONFIG_INITIALIZER. config->splitShare = 1
  // lets split children share resources; then aborting any communicator in
  // the family may make the others unusable. Using the same CUDA
  // device for multiple ranks of one communicator is not supported and may
  // hang. A thread initializing multiple devices must group those inits
  // (setting each device before its init); init calls cannot be aggregated
  // with communication calls in a group.
  [[nodiscard]] virtual ncclResult_t commInitRankConfig(
      ncclComm_t* comm,
      int nranks,
      ncclUniqueId commId,
      int rank,
      ncclConfig_t* config) = 0;

  // Collective. Like commInitRankConfig, but uses nId unique ids to spread
  // bootstrap load. All ranks must pass the same commIds array in the same
  // order. Ids should be created by ranks spread evenly across the job.
  [[nodiscard]] virtual ncclResult_t commInitRankScalable(
      ncclComm_t* comm,
      int nranks,
      int rank,
      int nId,
      ncclUniqueId* commIds,
      ncclConfig_t* config) = 0;

  // Intra-node collective: all ranks of comm on the same node must call it or
  // it hangs. Flushes outstanding operations (finalize) and frees resources.
  // comm must not be accessed after this returns. May block unless the
  // communicator state is ncclSuccess (even if nonblocking).
  [[nodiscard]] virtual ncclResult_t commDestroy(ncclComm_t comm) = 0;

  // Collective: all active ranks must call it. Aborts uncompleted operations
  // and frees comm. For a safe abort, comm must be nonblocking and no thread
  // may be calling any NCCL operation while commAbort runs.
  [[nodiscard]] virtual ncclResult_t commAbort(ncclComm_t comm) = 0;

  // Local (per NCCL 2.32 src/init.cc; not documented upstream): only sets
  // this rank's abort flags and drains its streams and proxy; peers are not
  // notified, so each rank revokes its own comm. Revokes in-flight operations
  // without freeing resources. Always passes revokeFlags =
  // NCCL_REVOKE_DEFAULT (0). May return ncclInProgress; poll
  // commGetAsyncError until ncclSuccess. Once complete, comm is quiesced and
  // safe for commDestroy, commSplit and commShrink. New collectives on a
  // revoked comm return ncclInvalidUsage. splitShare and shrinkShare are
  // disabled for a revoked parent. Returns ncclInvalidUsage without
  // NCCL_HAS_COMM_REVOKE.
  [[nodiscard]] virtual ncclResult_t commRevoke(ncclComm_t comm) = 0;

  // Local. Queries progress and errors of asynchronous operations on comm.
  // Operations without a stream are complete when this reports ncclSuccess;
  // stream operations report success once enqueued but may report errors
  // here later. On an error, abort comm; nothing can be assumed about the
  // completion or correctness of enqueued operations.
  [[nodiscard]] virtual ncclResult_t commGetAsyncError(
      ncclComm_t comm,
      ncclResult_t* asyncError) = 0;

  // Collective over all ranks of comm. Ranks with the same color form a new
  // communicator, ordered by key (ties broken by rank in comm). color must be
  // non-negative, or NCCL_SPLIT_NOCOLOR to not join any group (newcomm is
  // set to NULL). A null config inherits the parent's config. There must be
  // no outstanding NCCL operations on comm, or it may deadlock. If comm is
  // nonblocking, a hung split can be stopped by aborting comm, then newcomm.
  [[nodiscard]] virtual ncclResult_t commSplit(
      ncclComm_t comm,
      int color,
      int key,
      ncclComm_t* newcomm,
      ncclConfig_t* config) = 0;

  // Collective over the ranks of comm that are not excluded; excluded ranks
  // must not call it. Ranks in newcomm are renumbered contiguously. A null
  // config inherits the parent's config. shrinkFlags:
  // - NCCL_SHRINK_DEFAULT (0): there must be no outstanding operations on
  //   comm. Parent resources may be reused if shrinkShare is set in the
  //   parent's config.
  // - NCCL_SHRINK_ABORT: aborts outstanding operations on comm first (use
  //   after an error) and shares no resources. comm is not freed; the caller
  //   decides whether to commAbort it.
  // Returns ncclInvalidUsage on NCCL < 2.27.
  [[nodiscard]] virtual ncclResult_t commShrink(
      ncclComm_t comm,
      int* excludeRanksList,
      int excludeRanksCount,
      ncclComm_t* newcomm,
      ncclConfig_t* config,
      int shrinkFlags) = 0;

  // Local. Generates the id for commGrow. Must be called by exactly one
  // existing rank (coordinator) per grow, with no outstanding operations on
  // comm; distribute the id to the new ranks. Returns ncclInvalidUsage on
  // NCCL < 2.29.
  [[nodiscard]] virtual ncclResult_t commGetUniqueId(
      ncclComm_t comm,
      ncclUniqueId* uniqueId) = 0;

  // Collective over all existing ranks and all new ranks. Creates newcomm
  // with nRanks (> size of comm) ranks. Existing ranks pass comm, rank = -1
  // (they keep their rank) and uniqueId is ignored. New ranks pass comm =
  // NULL, rank >= size of comm, and the id from commGetUniqueId. There must
  // be no outstanding operations on comm. A null config inherits the
  // parent's config (existing ranks) or uses defaults (new ranks). After the
  // grow completes, the parent should be destroyed with commDestroy. Returns
  // ncclInvalidUsage on NCCL < 2.29.
  [[nodiscard]] virtual ncclResult_t commGrow(
      ncclComm_t comm,
      int nRanks,
      const ncclUniqueId* uniqueId,
      int rank,
      ncclComm_t* newcomm,
      ncclConfig_t* config) = 0;

  // Memory registration

  // Local. Registers buffer for zero-copy communication on comm; returns a
  // handle for commDeregister. If any rank passes registered buffers to a
  // collective, all ranks must, or behavior is undefined. For NVLS
  // collectives, buffers must use the same offset from the start of the
  // registered buffer on all ranks. NVLS requires memAlloc (or a qualified
  // VMM allocator). For intra-node registration, registering cudaMalloc
  // buffers is unsafe (hangs, segfaults on abort) and disabled unless
  // NCCL_LEGACY_CUDA_REGISTER=1. Mixing buffers from different allocators
  // may be undefined. Network registration is skipped while PXN is enabled
  // (NCCL_PXN_DISABLE=1 disables PXN).
  [[nodiscard]] virtual ncclResult_t commRegister(
      ncclComm_t comm,
      void* buffer,
      size_t size,
      void** handle) = 0;

  // Local. Deregisters a buffer registered with commRegister.
  [[nodiscard]] virtual ncclResult_t commDeregister(
      ncclComm_t comm,
      void* handle) = 0;

  // A coalescing window holds a data call (point-to-point, collective, signal)
  // only if CoalescingNcclApi (CoalescingNCCL.cpp) overrides it.
  // Point-to-point operations
  //
  // The peer must post the matching recv/send with the same count and
  // datatype. Blocking for the GPU: send/recv pairs that must progress
  // concurrently (e.g. sendrecv, all-to-all) must be inside one
  // groupStart/groupEnd. Operations to the same peer within a group run in
  // order.

  // Point-to-point with peer. Sends count elements from sendbuff.
  [[nodiscard]] virtual ncclResult_t send(
      const void* sendbuff,
      size_t count,
      ncclDataType_t datatype,
      int peer,
      ncclComm_t comm,
      cudaStream_t stream) = 0;

  // Point-to-point with peer. Receives count elements into recvbuff.
  [[nodiscard]] virtual ncclResult_t recv(
      void* recvbuff,
      size_t count,
      ncclDataType_t datatype,
      int peer,
      ncclComm_t comm,
      cudaStream_t stream) = 0;

  // Collective operations
  //
  // All collectives are Collective over comm: every rank must call the same
  // collectives in the same order. A non-null config.data (from
  // materializeCollConfig) calls the nccl*Config variant; it must be set
  // identically on all ranks and returns ncclInvalidUsage on NCCL < 2.31.

  // Copies count elements from sendbuff on root to recvbuff on all ranks.
  // sendbuff is only used on root. In place if sendbuff == recvbuff.
  [[nodiscard]] virtual ncclResult_t broadcast(
      const void* sendbuff,
      void* recvbuff,
      size_t count,
      ncclDataType_t datatype,
      int root,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config = {}) = 0;

  // In-place broadcast (ncclBcast). With config, calls
  // ncclBroadcastConfig(buff, buff, ...).
  [[nodiscard]] virtual ncclResult_t bcast(
      void* buff,
      size_t count,
      ncclDataType_t datatype,
      int root,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config = {}) = 0;

  // Reduces count elements across ranks with op; result in recvbuff on all
  // ranks. In place if sendbuff == recvbuff.
  [[nodiscard]] virtual ncclResult_t allReduce(
      const void* sendbuff,
      void* recvbuff,
      size_t count,
      ncclDataType_t datatype,
      ncclRedOp_t op,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config = {}) = 0;

  // Like allReduce, but the result is only written to recvbuff on root.
  // recvbuff is only used on root. In place if sendbuff == recvbuff.
  [[nodiscard]] virtual ncclResult_t reduce(
      const void* sendbuff,
      void* recvbuff,
      size_t count,
      ncclDataType_t datatype,
      ncclRedOp_t op,
      int root,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config = {}) = 0;

  // Gathers sendcount elements from each rank into recvbuff, ordered by rank.
  // recvbuff must hold at least nranks * sendcount elements. In place if
  // sendbuff == recvbuff + rank * sendcount.
  [[nodiscard]] virtual ncclResult_t allGather(
      const void* sendbuff,
      void* recvbuff,
      size_t sendcount,
      ncclDataType_t datatype,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config = {}) = 0;

  // Reduces nranks * recvcount elements of sendbuff with op; rank i gets
  // block i in recvbuff. sendbuff must hold at least nranks * recvcount
  // elements. In place if recvbuff == sendbuff + rank * recvcount.
  [[nodiscard]] virtual ncclResult_t reduceScatter(
      const void* sendbuff,
      void* recvbuff,
      size_t recvcount,
      ncclDataType_t datatype,
      ncclRedOp_t op,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config = {}) = 0;

  // Sends count elements to each rank; block j of sendbuff goes to rank j
  // and block i of recvbuff comes from rank i. Both buffers must hold at
  // least nranks * count elements. In place is not supported. Returns
  // ncclInvalidUsage on NCCL < 2.28.
  [[nodiscard]] virtual ncclResult_t allToAll(
      const void* sendbuff,
      void* recvbuff,
      size_t count,
      ncclDataType_t datatype,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config = {}) = 0;

  // Gathers count elements from each rank into recvbuff on root, ordered by
  // rank. recvbuff is only used on root and must hold at least nranks * count
  // elements. In place if sendbuff == recvbuff + root * count. Returns
  // ncclInvalidUsage on NCCL < 2.28.3 and in implementations that do not
  // override it.
  // Not pure so existing NcclApi implementations keep compiling.
  [[nodiscard]] virtual ncclResult_t gather(
      const void* /*sendbuff*/,
      void* /*recvbuff*/,
      size_t /*count*/,
      ncclDataType_t /*datatype*/,
      int /*root*/,
      ncclComm_t /*comm*/,
      cudaStream_t /*stream*/,
      const MaterializedCollectiveConfig& /*config*/ = {}) {
    return ncclInvalidUsage;
  }

  // Group operations
  //
  // groupStart is Local (thread-local state). Between groupStart and
  // groupEnd, NCCL calls do not block on inter-CPU synchronization and
  // operations may not be enqueued yet; the grouped operations are only
  // started as a whole during the outermost groupEnd, which returns once all
  // are enqueued, not completed. With commInitRankConfig calls in the group,
  // groupEnd waits for all communicators to be initialized. Only synchronize
  // streams (e.g. cudaStreamSynchronize) after groupEnd. All operations in a
  // group must be issued by one thread. Using multiple streams in one group
  // makes those streams wait on each other. With nonblocking communicators
  // groupEnd may return ncclInProgress.
  [[nodiscard]] virtual ncclResult_t groupStart() = 0;
  [[nodiscard]] virtual ncclResult_t groupEnd() = 0;
#ifdef NCCL_SIM_INFO_INITIALIZER
  // Local. Simulates groupEnd and returns NCCL's simulation info.
  [[nodiscard]] virtual ncclResult_t groupSimulateEnd(
      ncclSimInfo_t* simInfo) = 0;
#endif

  // Local. Rank of the caller in comm.
  [[nodiscard]] virtual ncclResult_t commUserRank(
      ncclComm_t comm,
      int* userRank) = 0;
  // Local. Number of ranks in comm.
  [[nodiscard]] virtual ncclResult_t commCount(ncclComm_t comm, int* count) = 0;

  // Local. Creates a PreMulSum op: multiplies inputs by *scalar, then sums.
  // The op is only valid for collectives on comm with this datatype.
  // residence is ncclScalarHostImmediate (scalar read on the host during
  // this call) or ncclScalarDevice (scalar in device memory, read when the
  // collective runs).
  [[nodiscard]] virtual ncclResult_t redOpCreatePreMulSum(
      ncclRedOp_t* op,
      void* scalar,
      ncclDataType_t datatype,
      ncclScalarResidence_t residence,
      ncclComm_t comm) = 0;
  // Local. Destroys op. Call only after the last NCCL call using op has
  // returned.
  [[nodiscard]] virtual ncclResult_t redOpDestroy(
      ncclRedOp_t op,
      ncclComm_t comm) = 0;

  // Local. Allocates a GPU buffer suitable for NCCL optimizations
  // (registration, NVLS). The actual allocation may be larger than size.
  // Free with memFree.
  [[nodiscard]] virtual ncclResult_t memAlloc(void** buff, size_t size) = 0;
  // Local. Frees memory allocated by memAlloc.
  [[nodiscard]] virtual ncclResult_t memFree(void* buff) = 0;

  // Local, process-global. Sets the PSK for TLS on NCCL's TCP sockets
  // (ncclSetEncryption with NCCL_ENCRYPTION_MODE_PSK); nullptr disables it.
  // Call before getUniqueId or any other call that may open network
  // connections. All communicating processes must use the same PSK and keep
  // it unchanged for the job. The PSK must be at least 32 bytes. Available on
  // NCCL 2.32.3+, not on ROCm (older NCCL headers: returns ncclInvalidUsage).
  [[nodiscard]] virtual ncclResult_t setEncryptionPsk(const char* psk) = 0;

  // Memory offload (suspend/resume) operations.
  // Available on NCCL 2.29.7+ (older NCCL headers: returns ncclInvalidUsage).

  // Suspends comm to free resources; comm cannot be used for any NCCL
  // operation until commResume. There must be no outstanding operations on
  // comm. flags: NCCL_SUSPEND_MEM releases dynamic GPU memory.
  [[nodiscard]] virtual ncclResult_t commSuspend(
      ncclComm_t comm,
      int flags) = 0;
  // Resumes a suspended comm; it is fully usable once this succeeds.
  [[nodiscard]] virtual ncclResult_t commResume(ncclComm_t comm) = 0;
  // Local. Reads the memory statistic stat (an ncclCommMemStat_t value, e.g.
  // ncclStatGpuMemSuspend, ncclStatGpuMemTotal) into *value.
  [[nodiscard]] virtual ncclResult_t commMemStats(
      ncclComm_t comm,
      int stat,
      uint64_t* value) = 0;

  // Window / one-sided RMA operations.
  // Available on NCCL 2.29+ (older NCCL headers: returns ncclInvalidUsage).

  // Collective: every rank of comm must register. size may differ per rank;
  // later operations must only access valid ranges. Inside a group, *win may
  // not be set until groupEnd. buffer must be from memAlloc (or other
  // CUDA VMM allocations). Registering the same buffer symmetrically more
  // than once and passing it to host APIs is undefined. winFlags include
  // NCCL_WIN_DEFAULT and NCCL_WIN_COLL_SYMMETRIC, which requires the same
  // buffer offset on all ranks for collectives (see upstream flags docs for
  // others, e.g. NCCL_WIN_CFT_COUNTED requires 256-byte alignment).
  [[nodiscard]] virtual ncclResult_t commWindowRegister(
      ncclComm_t comm,
      void* buffer,
      size_t size,
      ncclWindow_t* win,
      int winFlags) = 0;

  // Local. Deregisters win. The caller must ensure no NCCL operation is
  // still accessing the buffer.
  [[nodiscard]] virtual ncclResult_t commWindowDeregister(
      ncclComm_t comm,
      ncclWindow_t win) = 0;

  // Local. Returns the local user buffer pointer registered for win (not
  // documented upstream).
  [[nodiscard]] virtual ncclResult_t winGetUserPtr(
      ncclComm_t comm,
      ncclWindow_t win,
      void** outUserPtr) = 0;

  // One-sided with peer; peer does not issue a matching call. Writes count
  // elements from localbuff into peerWin at peerWinOffset on peer, then
  // updates signal sigIdx on peer. Within a group, ops to different peers or
  // ctxs may complete in any order; ops to the same peer and ctx run in
  // order.
  // localbuff must also be in a registered window. sigIdx and ctx must be 0
  // before NCCL 2.31; later they must be in [0, numRmaSig) and [0,
  // numRmaCtx) from the comm config. flags must be 0. Return means
  // enqueued; localbuff may be reused once the stream op completes. When the
  // peer observes the signal, this put and all earlier put/signal ops to the
  // same peer and ctx are complete.
  [[nodiscard]] virtual ncclResult_t putSignal(
      const void* localbuff,
      size_t count,
      ncclDataType_t datatype,
      int peer,
      ncclWindow_t peerWin,
      size_t peerWinOffset,
      int sigIdx,
      int ctx,
      unsigned int flags,
      ncclComm_t comm,
      cudaStream_t stream) = 0;

  // One-sided with peer. Signals sigIdx on peer without transferring data;
  // same sigIdx, ctx, flags and ordering rules as putSignal. On NCCL 2.31+,
  // without a prior commWindowRegister, signal and waitSignal require
  // config->rmaEagerInit = 1 (or NCCL_RMA_EAGER_INIT=1), else they return
  // ncclInvalidUsage.
  [[nodiscard]] virtual ncclResult_t signal(
      int peer,
      int sigIdx,
      int ctx,
      unsigned int flags,
      ncclComm_t comm,
      cudaStream_t stream) = 0;

  // Waits (on stream) for signals from peer. When the stream op completes,
  // opCnt signals on (sigIdx, ctx) from peer have arrived and the data of the
  // corresponding puts is visible. sigIdx and ctx follow the same ranges as
  // putSignal.
  // Unlike ncclWaitSignal, this takes a single descriptor (peer, sigIdx,
  // ctx, opCnt) -- the only shape currently consumed by TorchCommNCCLWindow.
  // Multi-descriptor waits can be added if needed.
  [[nodiscard]] virtual ncclResult_t waitSignal(
      int peer,
      int sigIdx,
      int ctx,
      int opCnt,
      ncclComm_t comm,
      cudaStream_t stream) = 0;
};

/**
 * Default implementation that calls the underlying NCCL APIs directly.
 */
class DefaultNcclApi : public NcclApi {
 public:
  ~DefaultNcclApi() override = default;

  // Error handling
  std::string_view getErrorString(ncclResult_t result) override;
  std::string getLastError(ncclComm_t comm) override;

  // Unique ID generation
  [[nodiscard]] ncclResult_t getUniqueId(ncclUniqueId* uniqueId) override;

  // Communicator management
  [[nodiscard]] ncclResult_t commInitRankConfig(
      ncclComm_t* comm,
      int nranks,
      ncclUniqueId commId,
      int rank,
      ncclConfig_t* config) override;

  [[nodiscard]] ncclResult_t commInitRankScalable(
      ncclComm_t* comm,
      int nranks,
      int rank,
      int nId,
      ncclUniqueId* commIds,
      ncclConfig_t* config) override;

  [[nodiscard]] ncclResult_t commDestroy(ncclComm_t comm) override;

  [[nodiscard]] ncclResult_t commAbort(ncclComm_t comm) override;

  [[nodiscard]] ncclResult_t commRevoke(ncclComm_t comm) override;

  [[nodiscard]] ncclResult_t commGetAsyncError(
      ncclComm_t comm,
      ncclResult_t* asyncError) override;

  [[nodiscard]] ncclResult_t commSplit(
      ncclComm_t comm,
      int color,
      int key,
      ncclComm_t* newcomm,
      ncclConfig_t* config) override;

  [[nodiscard]] ncclResult_t commShrink(
      ncclComm_t comm,
      int* excludeRanksList,
      int excludeRanksCount,
      ncclComm_t* newcomm,
      ncclConfig_t* config,
      int shrinkFlags) override;

  [[nodiscard]] ncclResult_t commGetUniqueId(
      ncclComm_t comm,
      ncclUniqueId* uniqueId) override;

  [[nodiscard]] ncclResult_t commGrow(
      ncclComm_t comm,
      int nRanks,
      const ncclUniqueId* uniqueId,
      int rank,
      ncclComm_t* newcomm,
      ncclConfig_t* config) override;

  [[nodiscard]] ncclResult_t commRegister(
      ncclComm_t comm,
      void* buffer,
      size_t size,
      void** handle) override;

  [[nodiscard]] ncclResult_t commDeregister(ncclComm_t comm, void* handle)
      override;

  [[nodiscard]] ncclResult_t setEncryptionPsk(const char* psk) override;

  [[nodiscard]] ncclResult_t commSuspend(ncclComm_t comm, int flags) override;
  [[nodiscard]] ncclResult_t commResume(ncclComm_t comm) override;
  [[nodiscard]] ncclResult_t commMemStats(
      ncclComm_t comm,
      int stat,
      uint64_t* value) override;

  // Point-to-point operations
  [[nodiscard]] ncclResult_t send(
      const void* sendbuff,
      size_t count,
      ncclDataType_t datatype,
      int peer,
      ncclComm_t comm,
      cudaStream_t stream) override;

  [[nodiscard]] ncclResult_t recv(
      void* recvbuff,
      size_t count,
      ncclDataType_t datatype,
      int peer,
      ncclComm_t comm,
      cudaStream_t stream) override;

  // Collective operations
  [[nodiscard]] ncclResult_t broadcast(
      const void* sendbuff,
      void* recvbuff,
      size_t count,
      ncclDataType_t datatype,
      int root,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config = {}) override;

  [[nodiscard]] ncclResult_t bcast(
      void* buff,
      size_t count,
      ncclDataType_t datatype,
      int root,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config = {}) override;

  [[nodiscard]] ncclResult_t allReduce(
      const void* sendbuff,
      void* recvbuff,
      size_t count,
      ncclDataType_t datatype,
      ncclRedOp_t op,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config = {}) override;

  [[nodiscard]] ncclResult_t reduce(
      const void* sendbuff,
      void* recvbuff,
      size_t count,
      ncclDataType_t datatype,
      ncclRedOp_t op,
      int root,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config = {}) override;

  [[nodiscard]] ncclResult_t allGather(
      const void* sendbuff,
      void* recvbuff,
      size_t sendcount,
      ncclDataType_t datatype,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config = {}) override;

  [[nodiscard]] ncclResult_t reduceScatter(
      const void* sendbuff,
      void* recvbuff,
      size_t recvcount,
      ncclDataType_t datatype,
      ncclRedOp_t op,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config = {}) override;

  [[nodiscard]] ncclResult_t allToAll(
      const void* sendbuff,
      void* recvbuff,
      size_t count,
      ncclDataType_t datatype,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config = {}) override;

  [[nodiscard]] ncclResult_t gather(
      const void* sendbuff,
      void* recvbuff,
      size_t count,
      ncclDataType_t datatype,
      int root,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config = {}) override;

  // Group operations
  [[nodiscard]] ncclResult_t groupStart() override;
  [[nodiscard]] ncclResult_t groupEnd() override;
#ifdef NCCL_SIM_INFO_INITIALIZER
  [[nodiscard]] ncclResult_t groupSimulateEnd(ncclSimInfo_t* simInfo) override;
#endif

  [[nodiscard]] ncclResult_t commUserRank(ncclComm_t comm, int* userRank)
      override;
  [[nodiscard]] ncclResult_t commCount(ncclComm_t comm, int* count) override;

  [[nodiscard]] ncclResult_t redOpCreatePreMulSum(
      ncclRedOp_t* op,
      void* scalar,
      ncclDataType_t datatype,
      ncclScalarResidence_t residence,
      ncclComm_t comm) override;
  [[nodiscard]] ncclResult_t redOpDestroy(ncclRedOp_t op, ncclComm_t comm)
      override;

  [[nodiscard]] ncclResult_t memAlloc(void** buff, size_t size) override;
  [[nodiscard]] ncclResult_t memFree(void* buff) override;

  [[nodiscard]] ncclResult_t commWindowRegister(
      ncclComm_t comm,
      void* buffer,
      size_t size,
      ncclWindow_t* win,
      int winFlags) override;

  [[nodiscard]] ncclResult_t commWindowDeregister(
      ncclComm_t comm,
      ncclWindow_t win) override;

  [[nodiscard]] ncclResult_t winGetUserPtr(
      ncclComm_t comm,
      ncclWindow_t win,
      void** outUserPtr) override;

  [[nodiscard]] ncclResult_t putSignal(
      const void* localbuff,
      size_t count,
      ncclDataType_t datatype,
      int peer,
      ncclWindow_t peerWin,
      size_t peerWinOffset,
      int sigIdx,
      int ctx,
      unsigned int flags,
      ncclComm_t comm,
      cudaStream_t stream) override;

  [[nodiscard]] ncclResult_t signal(
      int peer,
      int sigIdx,
      int ctx,
      unsigned int flags,
      ncclComm_t comm,
      cudaStream_t stream) override;

  [[nodiscard]] ncclResult_t waitSignal(
      int peer,
      int sigIdx,
      int ctx,
      int opCnt,
      ncclComm_t comm,
      cudaStream_t stream) override;

 private:
  mutable std::mutex api_mutex_;
};

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
