// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <torch/csrc/distributed/c10d/hooks/FlightRecorderHook.hpp>

#include <c10/core/Stream.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/util/Exception.h>
#include <c10/util/ScopeExit.h>
#include <c10/util/thread_name.h>
#include <torch/csrc/distributed/c10d/PrefixStore.hpp>
#include <torch/csrc/distributed/c10d/TCPStore.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <optional>
#include <set>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__GLIBCXX__)
#include <cxxabi.h>
#endif

namespace c10d {

namespace {

// Hook ids must not collide with user-registered hooks; carve out a range
// far above small hand-picked ids.
std::atomic<int64_t> next_hook_id{0x46524543 /* 'FREC' */};

// These must be spelled the way the trace analyzer spells them, i.e. match
// COLLECTIVES / P2P in torch/distributed/flight_recorder/components/types.py
// and the profiling titles the native backends use ("nccl:all_reduce",
// "gloo:all_gather", ...). Anything else makes Op() reject the entry.
std::string_view hookOpName(HookOpName name) {
  switch (name) {
    case HookOpName::SEND:
      return "send";
    case HookOpName::RECV:
      return "recv";
    case HookOpName::BROADCAST:
      return "broadcast";
    case HookOpName::ALLREDUCE:
      return "all_reduce";
    case HookOpName::ALLREDUCE_COALESCED:
      return "allreduce_coalesced";
    case HookOpName::REDUCE:
      return "reduce";
    case HookOpName::ALLGATHER:
      return "all_gather";
    case HookOpName::ALLGATHER_BASE:
      return "_all_gather_base";
    case HookOpName::ALLGATHER_COALESCED:
      return "allgather_coalesced";
    case HookOpName::ALLGATHER_INTO_TENSOR_COALESCED:
      return "all_gather_into_tensor_coalesced";
    case HookOpName::REDUCE_SCATTER:
      return "reduce_scatter";
    case HookOpName::REDUCE_SCATTER_BASE:
      return "_reduce_scatter_base";
    case HookOpName::REDUCE_SCATTER_TENSOR_COALESCED:
      return "reduce_scatter_tensor_coalesced";
    case HookOpName::ALLTOALL:
      return "all_to_all";
    case HookOpName::ALLTOALL_BASE:
      return "all_to_all_single";
    case HookOpName::BARRIER:
      return "barrier";
    case HookOpName::SCATTER:
      return "scatter";
    case HookOpName::GATHER:
      return "gather";
    // Lifecycle ops are never recorded.
    case HookOpName::SPLIT:
    case HookOpName::NEW_WINDOW:
    case HookOpName::RECONFIGURE:
    case HookOpName::UNKNOWN:
      break;
  }
  return "unknown";
}

bool isP2POp(HookOpName name) {
  return name == HookOpName::SEND || name == HookOpName::RECV;
}

// Group lifecycle ops, not collectives: native backends do not record them and
// the analyzer would read one as a collective every member must match.
bool isLifecycleOp(HookOpName name) {
  return name == HookOpName::SPLIT || name == HookOpName::NEW_WINDOW ||
      name == HookOpName::RECONFIGURE;
}

// The dispatcher schema for these has a single tensor list because they
// operate in place, so Ops.cpp fires the pre-hook with no output tensors and
// the entry would carry no output sizes or dtypes at all. The analyzer matches
// a rank's input sizes against its peers' output sizes, so that reads as a
// size mismatch on every rank (and, for reduce, as an unguarded index into an
// empty output list). The native backends record the same buffer on both sides
// -- ProcessGroupNCCL hands allreduce, reduce and broadcast the same tensor as
// input and output -- so mirror the inputs here. Not in Ops.cpp: the pre-hook
// args are shared with every other consumer.
bool recordsInPlace(HookOpName name) {
  return name == HookOpName::ALLREDUCE ||
      name == HookOpName::ALLREDUCE_COALESCED || name == HookOpName::REDUCE ||
      name == HookOpName::BROADCAST;
}

// The analyzer parses profiling_name as "<comm_lib>:<op>", plus a
// "<rank>-><peer>" / "<rank><-<peer>" suffix for p2p. Both ranks are
// group-local: Ops.cpp passes the dst/src it received from
// distributed_c10d.py, which canonicalizes to a group rank before calling
// ProcessGroup::send/recv, and ProcessGroupNCCL formats its own p2p names the
// same way from Backend::rank_.
//
// The comm_lib field is the backend's own name, taken from
// Backend::getBackendName() -- not ProcessGroup::getBackendName(), which maps
// through the BackendType enum and answers "custom" for everything outside it,
// nccl2 included.
std::string profilingName(
    const PreHookArgs& args,
    const std::string& backend,
    int rank) {
  auto op = hookOpName(args.name);
  switch (args.name) {
    case HookOpName::SEND:
      return c10::str(backend, ":", op, " ", rank, "->", args.root);
    case HookOpName::RECV:
      // recvAnysource has no peer to name -- the source is only known once a
      // message arrives -- and Ops.cpp fires the hook with root=-1 for it.
      // "?" is the analyzer's spelling for "unknown"; writing -1 instead made
      // it index the group's rank list from the end and pin the recv on the
      // highest-ranked member, inventing a peer that never sent anything.
      return args.root < 0
          ? c10::str(backend, ":", op, " ", rank, "<-?")
          : c10::str(backend, ":", op, " ", rank, "<-", args.root);
    default:
      return c10::str(backend, ":", op);
  }
}

// Backend names are arbitrary strings, but profiling_name is parsed by
// splitting on ":" into exactly two fields, so a colon inside the name has to
// go.
std::string sanitizeBackendName(std::string name) {
  std::replace(name.begin(), name.end(), ':', '_');
  return name;
}

std::optional<c10::Device> opDevice(const PreHookArgs& args) {
  if (args.device) {
    return args.device;
  }
  if (!args.input_tensors.empty() && args.input_tensors.front().defined()) {
    return args.input_tensors.front().device();
  }
  if (!args.output_tensors.empty() && args.output_tensors.front().defined()) {
    return args.output_tensors.front().device();
  }
  return std::nullopt;
}

// FlightRecorder keys pg_id by a per-recorder monotonic id in natively
// recording backends (ProcessGroupNCCL's local_id_). One process-wide counter
// for every hooked group: hooked groups never share a recorder with a natively
// recording backend (their ops are skipped), and two hooked groups get distinct
// ids from here whether or not they share one.
std::atomic<size_t> next_pg_id{0};

// Both accessors throw rather than return empty on a backend that does not
// implement them (Backend's defaults, which custom backends keep), and neither
// is required to record, so ask by trying.
c10::intrusive_ptr<Backend> tryGetBackend(
    ProcessGroup& pg,
    std::optional<c10::DeviceType> device) {
  try {
    return device ? pg.getBackend(*device) : pg.getDefaultBackend();
  } catch (const std::exception&) {
    return nullptr;
  }
}

c10::intrusive_ptr<Backend::Options> tryGetOptions(
    const c10::intrusive_ptr<Backend>& backend) {
  try {
    return backend->getBackendOptions();
  } catch (const std::exception&) {
    return nullptr;
  }
}

// Whether a CUDA graph capture (or the equivalent on another accelerator) is
// active on the stream an op on this device would be issued on. Asked through
// the device guard impl so the hook stays device agnostic.
//
// Both ways of answering false here are positive facts, not guesses: a device
// type with no guard impl registered has no capture mechanism at all, and a
// device whose current stream cannot even be obtained -- CUDA linked in but no
// visible GPU, say -- has no stream for a capture to be running on. "I do not
// know which device to ask" is a different answer and is not expressed here;
// see captureActive.
bool streamIsCapturing(c10::Device device) {
  if (device.is_cpu() || !c10::impl::hasDeviceGuardImpl(device.type())) {
    return false;
  }
  try {
    auto* guard_impl = c10::impl::getDeviceGuardImpl(device.type());
    return guard_impl->getStream(device).is_capturing();
  } catch (const std::exception&) {
    return false;
  }
}

// Separate from stock ProcessGroupNCCL's "exception_dump", which is never
// cleared and triggers its heartbeat monitor to kill surviving processes.
constexpr const char* kDumpSignalKey = "fr_hook_dump_signal";

std::string signalKey(int64_t n) {
  return c10::str(kDumpSignalKey, "/", n);
}

struct DumpCandidate {
  int64_t hook_id;
  std::string backend;
  bool has_abort_hook;
};

std::string selectCandidateBackend(
    const std::vector<DumpCandidate>& candidates) {
  for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) {
    if (it->has_abort_hook) {
      return it->backend;
    }
  }
  return candidates.empty() ? std::string{} : candidates.back().backend;
}

void eraseCandidate(std::vector<DumpCandidate>& candidates, int64_t hook_id) {
  candidates.erase(
      std::remove_if(
          candidates.begin(),
          candidates.end(),
          [hook_id](const DumpCandidate& candidate) {
            return candidate.hook_id == hook_id;
          }),
      candidates.end());
}

// Guards against dumping into destroyed statics during process teardown.
std::atomic<bool> process_exiting{false};

// Detached on stop: remove() holds the GIL, which a dumping poller may need.
struct DumpSignalPoller {
  DumpSignalPoller(
      c10::intrusive_ptr<Store> store,
      std::chrono::milliseconds interval)
      : store(std::move(store)), interval(interval) {}

  bool stoppedLocked() const {
    return stop || process_exiting.load();
  }

  bool stopped() {
    std::lock_guard<std::mutex> lock(mutex);
    return stoppedLocked();
  }

  c10::intrusive_ptr<Store> store;
  std::chrono::milliseconds interval;
  std::mutex mutex;
  std::condition_variable cv;
  bool stop = false;
  std::vector<DumpCandidate> candidates;
  std::optional<int64_t> seen;
  uint64_t generation = 0;
};

// Intentionally leaked so detached poller / abandoned dump threads cannot hit
// destroyed synchronization primitives during process exit.
struct HookState {
  std::mutex dump_mutex;
  bool dumped = false;
  std::atomic<uint64_t> arm_generation{0};
  bool dump_signal_sent = false;
  size_t broadcasts_in_flight = 0;
  std::condition_variable broadcast_done;
  std::unordered_map<const Backend*, uint64_t> backend_armed;
  std::atomic<int> dump_wait_ms{15 * 1000};

  // Leaf lock: timed-out futures parked here so ~future() does not block.
  std::mutex abandoned_mutex;
  std::vector<std::future<void>> abandoned_dumps;

  std::mutex poller_mutex;
  std::shared_ptr<DumpSignalPoller> poller;
};

HookState& hookState() {
  static auto* state = new HookState();
  return *state;
}

bool rearmedSince(const Backend* backend, uint64_t generation) {
  auto& hs = hookState();
  auto it = hs.backend_armed.find(backend);
  return it != hs.backend_armed.end() && it->second > generation;
}

bool dumpOnTimeout() {
  static const bool enabled = getCvarBool(TORCH_FR_DUMP_ON_TIMEOUT, true);
  return enabled;
}

enum class DumpTrigger {
  Failure,
  PeerSignal,
};

void dumpTraceOnce(
    const std::string& backend,
    const std::string& reason,
    uint64_t generation,
    DumpTrigger trigger) {
  const bool signalled = trigger == DumpTrigger::PeerSignal;
  if (process_exiting.load()) {
    return;
  }
  auto& hs = hookState();
  // Serialize so an aborting thread waits for any in-flight dump to finish.
  std::lock_guard<std::mutex> lock(hs.dump_mutex);
  if (hs.dumped || generation != hs.arm_generation) {
    return;
  }

  bool include_stack_traces = getCvarBool(TORCH_INCLUDE_STACK_TRACE, true);
  const auto only_active = getCvarBool(TORCH_INCLUDE_ONLY_ACTIVE, false);
  const std::chrono::milliseconds wait{hs.dump_wait_ms.load()};
  hs.dumped = true;
  if (signalled) {
    hs.dump_signal_sent = true;
  }
  LOG(ERROR) << "FlightRecorderHook: dumping trace on " << reason;
  while (true) {
    std::future<void> dump;
    try {
      dump = std::async(
          std::launch::async, [include_stack_traces, only_active, backend]() {
            try {
              if (!try_dump_fr_trace_file(
                      /*includeCollectives=*/true,
                      include_stack_traces,
                      only_active,
                      backend)) {
                LOG(ERROR) << "FlightRecorderHook: no trace to dump.";
              }
#if defined(__GLIBCXX__)
            } catch (abi::__forced_unwind&) {
              // Must rethrow on libstdc++ or thread exit aborts the process.
              throw;
#endif
            } catch (const std::exception& e) {
              LOG(ERROR) << "FlightRecorderHook: trace dump failed: "
                         << e.what();
            } catch (...) {
              LOG(ERROR) << "FlightRecorderHook: trace dump failed.";
            }
          });
    } catch (const std::exception& e) {
      LOG(ERROR) << "FlightRecorderHook: cannot start trace dump: " << e.what();
      return;
    }
    if (dump.wait_for(wait) == std::future_status::ready) {
      try {
        dump.get();
        return;
      } catch (const std::future_error&) {
        // The attempt's thread was ended (see __forced_unwind above).
        if (!include_stack_traces) {
          LOG(ERROR) << "FlightRecorderHook: trace dump was ended before it "
                        "finished, giving up.";
          return;
        }
        LOG(ERROR) << "FlightRecorderHook: trace dump was ended before it "
                      "finished, retrying without stack traces.";
      }
    } else {
      {
        std::lock_guard<std::mutex> abandoned_lock(hs.abandoned_mutex);
        hs.abandoned_dumps.push_back(std::move(dump));
      }
      if (!include_stack_traces) {
        LOG(ERROR) << "FlightRecorderHook: trace dump did not finish within "
                   << wait.count() << " ms, giving up.";
        return;
      }
      LOG(ERROR) << "FlightRecorderHook: trace dump did not finish within "
                 << wait.count()
                 << " ms, retrying without stack traces. Set "
                    "TORCH_INCLUDE_STACK_TRACE=0 to skip the first attempt.";
    }
    include_stack_traces = false;
  }
}

void broadcastDumpSignal(
    const c10::intrusive_ptr<Store>& store,
    int rank,
    uint64_t generation) {
  if (!store) {
    return;
  }
  auto& hs = hookState();
  {
    std::lock_guard<std::mutex> lock(hs.dump_mutex);
    if (hs.dump_signal_sent || generation != hs.arm_generation) {
      return;
    }
    hs.dump_signal_sent = true;
    ++hs.broadcasts_in_flight;
  }
  std::optional<int64_t> signals;
  auto done = c10::make_scope_exit([&]() noexcept {
    {
      std::lock_guard<std::mutex> lock(hs.dump_mutex);
      if (!signals && generation == hs.arm_generation) {
        hs.dump_signal_sent = false;
      }
      --hs.broadcasts_in_flight;
    }
    hs.broadcast_done.notify_all();
  });
  try {
    signals = store->add(kDumpSignalKey, 1);
    store->set(signalKey(*signals), "");
  } catch (const std::exception& e) {
    LOG(ERROR) << "FlightRecorderHook: rank " << rank
               << " cannot broadcast dump signal: " << e.what();
  } catch (...) {
    LOG(ERROR) << "FlightRecorderHook: rank " << rank
               << " cannot broadcast dump signal: unknown exception";
  }
}

// Not add(key, 0): on FileStore that appends to the file on every poll.
int64_t readCounter(Store& store, const std::string& key) {
  if (!store.check({key})) {
    return 0;
  }
  const auto value = store.get(key);
  if (value.empty()) {
    return 0;
  }
  return std::stoll(std::string(value.begin(), value.end()));
}

int64_t readSignals(Store& store) {
  return readCounter(store, kDumpSignalKey);
}

// Run on an unpublished poller outside poller_mutex: Python stores need the
// GIL, which remove() holds.
void takeBaseline(DumpSignalPoller& state, uint64_t generation) {
  std::optional<int64_t> signals;
  try {
    signals = readSignals(*state.store);
  } catch (const std::exception& e) {
    LOG(WARNING) << "FlightRecorderHook: cannot read dump signal count: "
                 << e.what();
  }
  state.seen = signals;
  state.generation = generation;
}

void onSignalCount(DumpSignalPoller& state, int64_t signals) {
  bool signaled = false;
  uint64_t generation = 0;
  std::string backend;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    generation = state.generation;
    signaled = state.seen && signals > *state.seen;
    if (!state.seen || signaled) {
      state.seen = signals;
    }
    if (signaled) {
      backend = selectCandidateBackend(state.candidates);
    }
  }
  if (signaled && !backend.empty()) {
    dumpTraceOnce(
        backend,
        "dump signal from another rank",
        generation,
        DumpTrigger::PeerSignal);
  }
}

// Dedicated TCPStore connection so blocking wait() does not stall PG calls.
c10::intrusive_ptr<Store> waitingStore(Store& store) {
  if (dynamic_cast<TCPStore*>(&store) == nullptr) {
    return nullptr;
  }
  try {
    return store.clone();
  } catch (const std::exception& e) {
    LOG(WARNING) << "FlightRecorderHook: cannot open a store connection to "
                 << "wait for dump signals on, polling instead: " << e.what();
    return nullptr;
  }
}

// Returns false when stopped; returns true to fall back to polling on error.
bool waitForDumpSignals(DumpSignalPoller& state, Store& store) {
  const auto store_timeout = store.getTimeout();
  const auto max_slice =
      std::max(state.interval, std::chrono::milliseconds(5000));
  const auto timeout = store_timeout == Store::kNoTimeout
      ? max_slice
      : std::min(store_timeout, max_slice);
  while (!state.stopped()) {
    try {
      std::optional<int64_t> next;
      {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (state.seen) {
          next = *state.seen + 1;
        }
      }
      // Unset if the baseline read failed: read it first.
      if (next) {
        const auto start = std::chrono::steady_clock::now();
        try {
          store.wait({signalKey(*next)}, timeout);
        } catch (const c10::DistStoreError&) {
          // Timed out (or interrupted): check the count, and wait again. Not
          // at once if it returned early, which would spin.
          const auto min_wait = std::min(state.interval, timeout);
          if (std::chrono::steady_clock::now() - start < min_wait) {
            std::unique_lock<std::mutex> lock(state.mutex);
            state.cv.wait_for(
                lock, min_wait, [&] { return state.stoppedLocked(); });
          }
        }
        if (state.stopped()) {
          break;
        }
      }
      onSignalCount(state, readSignals(store));
    } catch (const std::exception& e) {
      if (state.stopped()) {
        break;
      }
      LOG(WARNING) << "FlightRecorderHook: cannot wait for dump signals, "
                   << "polling instead: " << e.what();
      return true;
    }
  }
  return false;
}

void pollDumpSignal(std::shared_ptr<DumpSignalPoller> state) {
  c10::setThreadName("pt_fr_dump_sig");
  if (auto store = waitingStore(*state->store)) {
    if (!waitForDumpSignals(*state, *store)) {
      return;
    }
  }
  bool failing = false;
  while (!state->stopped()) {
    try {
      const auto signals = readSignals(*state->store);
      if (failing) {
        LOG(INFO) << "FlightRecorderHook: polling for dump signals again.";
        failing = false;
      }
      onSignalCount(*state, signals);
    } catch (const std::exception& e) {
      // Retried next interval: the store may be briefly unreachable.
      if (!failing) {
        LOG(WARNING) << "FlightRecorderHook: cannot poll for dump signals: "
                     << e.what();
        failing = true;
      }
    }
    std::unique_lock<std::mutex> lock(state->mutex);
    state->cv.wait_for(
        lock, state->interval, [&] { return state->stoppedLocked(); });
  }
}

void startDumpSignalPoller(
    int64_t hook_id,
    c10::intrusive_ptr<Store> store,
    std::string backend,
    bool has_abort_hook,
    std::chrono::milliseconds interval) {
  auto& hs = hookState();
  auto attachToExistingLocked = [&]() {
    if (!hs.poller) {
      return false;
    }
    std::lock_guard<std::mutex> state_lock(hs.poller->mutex);
    hs.poller->candidates.push_back(
        {hook_id, std::move(backend), has_abort_hook});
    return true;
  };
  {
    std::lock_guard<std::mutex> lock(hs.poller_mutex);
    if (attachToExistingLocked()) {
      return;
    }
  }
  auto state = std::make_shared<DumpSignalPoller>(std::move(store), interval);
  while (true) {
    const uint64_t base_gen = hs.arm_generation.load();
    takeBaseline(*state, base_gen);
    std::scoped_lock lock(hs.poller_mutex, hs.dump_mutex);
    if (attachToExistingLocked()) {
      return;
    }
    if (hs.arm_generation.load() != base_gen) {
      continue;
    }
    state->candidates.push_back({hook_id, std::move(backend), has_abort_hook});
    std::thread(pollDumpSignal, state).detach();
    hs.poller = std::move(state);
    return;
  }
}

void stopDumpSignalPoller(int64_t hook_id) {
  auto& hs = hookState();
  std::shared_ptr<DumpSignalPoller> state;
  {
    std::lock_guard<std::mutex> lock(hs.poller_mutex);
    if (!hs.poller) {
      return;
    }
    bool empty = false;
    {
      std::lock_guard<std::mutex> state_lock(hs.poller->mutex);
      eraseCandidate(hs.poller->candidates, hook_id);
      empty = hs.poller->candidates.empty();
    }
    if (!empty) {
      return;
    }
    state = std::exchange(hs.poller, nullptr);
  }
  {
    std::lock_guard<std::mutex> lock(state->mutex);
    state->stop = true;
  }
  state->cv.notify_all();
}

} // namespace

std::shared_ptr<FlightRecorderHook> FlightRecorderHook::attach(
    c10::intrusive_ptr<ProcessGroup> pg,
    std::vector<uint64_t> global_ranks) {
  // Validate env vars eagerly so malformed values fail attach().
  const std::chrono::milliseconds poll_interval{
      std::max(getCvarInt(TORCH_FR_COORD_CHECK_MILSEC, 1000), 1)};
  hookState().dump_wait_ms =
      std::max(getCvarInt(TORCH_FR_WAIT_TIMEOUT_DUMP_MILSEC, 15 * 1000), 0);
  getCvarBool(TORCH_INCLUDE_STACK_TRACE, true);
  getCvarBool(TORCH_INCLUDE_ONLY_ACTIVE, false);
  auto hook = std::shared_ptr<FlightRecorderHook>(
      new FlightRecorderHook(std::move(pg), std::move(global_ranks)));
  // Constructed after the recorder registry so it runs before it tears down.
  static auto process_exit_mark =
      c10::make_scope_exit([] { process_exiting = true; });
  // Registration is deferred out of the constructor (shared_from_this is
  // invalid in a ctor). The lambdas hold a weak_ptr so the hook -> pg -> hook
  // cycle is broken: when the caller drops the returned handle, the hook
  // destructor unregisters from the process group.
  std::weak_ptr<FlightRecorderHook> weak = hook;
  hook->pg_->registerPreHook(hook->hook_id_, [weak](const PreHookArgs& args) {
    if (auto self = weak.lock()) {
      self->onPre(args);
    }
  });
  hook->pg_->registerPostHook(hook->hook_id_, [weak](const PostHookArgs& args) {
    if (auto self = weak.lock()) {
      self->onPost(args);
    }
  });
  // The dump-on-failure trigger. Abort hooks are optional -- gloo has none and
  // Backend's default implementation throws -- and recording is useful either
  // way, so ask before registering rather than swallowing the exception, which
  // would also hide a registration that failed for a real reason.
  if (hook->pg_->supportsAbortHooks()) {
    hook->pg_->registerAbortHook(hook->hook_id_, [weak]() {
      if (auto self = weak.lock()) {
        self->onAbort();
      }
    });
    hook->abort_hook_registered_ = true;
  }
  if (dumpOnTimeout() && hook->global_store_ &&
      hook->default_target_.recorder != nullptr) {
    startDumpSignalPoller(
        hook->hook_id_,
        hook->global_store_,
        hook->default_target_.name,
        hook->abort_hook_registered_,
        poll_interval);
    hook->polls_dump_signal_ = true;
  }
  return hook;
}

FlightRecorderHook::FlightRecorderHook(
    c10::intrusive_ptr<ProcessGroup> pg,
    std::vector<uint64_t> global_ranks)
    : pg_(std::move(pg)),
      hook_id_(next_hook_id++),
      pg_id_(next_pg_id++),
      pg_status_(std::make_shared<ProcessGroupStatus>()) {
  TORCH_CHECK(pg_, "FlightRecorderHook: null process group");
  global_store_ = pg_->getStore();
  if (auto* prefix = dynamic_cast<PrefixStore*>(global_store_.get())) {
    global_store_ = prefix->getUnderlyingNonPrefixStore();
  }

  auto makeTarget = [](const c10::intrusive_ptr<Backend>& backend) {
    BackendTarget target;
    auto name = sanitizeBackendName(backend->getBackendName());
    if (!name.empty()) {
      target.name = std::move(name);
    }
    // Backends that write to a FlightRecorder themselves keep their entries:
    // recording their ops here too would put a second, independently sequenced
    // entry in the trace for every collective. Resolved per device rather than
    // per group so a mixed "cpu:gloo,cuda:nccl" group still gets its CPU half
    // recorded.
    if (!recordsFlightRecorderNatively(target.name)) {
      target.recorder = getFlightRecorder(target.name);
    }
    target.options = tryGetOptions(backend);
    target.backend = backend.get();
    return target;
  };

  if (auto backend = tryGetBackend(*pg_, std::nullopt)) {
    default_target_ = makeTarget(backend);
    if (global_ranks.empty()) {
      if (auto options = tryGetOptions(backend)) {
        global_ranks = options->global_ranks_in_group;
      }
    }
  }
  for (const auto& device : pg_->getDeviceTypes()) {
    if (auto backend = tryGetBackend(*pg_, device.type())) {
      targets_[device.type()] = makeTarget(backend);
    }
  }

  auto local_rank = static_cast<size_t>(pg_->getRank());
  auto pg_name = std::make_tuple(pg_->getGroupName(), pg_->getGroupDesc());
  std::set<FlightRecorder<c10::Event>*> recorders{default_target_.recorder};
  for (const auto& [device, target] : targets_) {
    recorders.insert(target.recorder);
  }
  recorders.erase(nullptr);
  // Publishing a mapping we do not have is worse than publishing none. For a
  // subgroup, 0..size-1 makes its members claim global ranks that belong to
  // other processes: record_pg_ranks then reports a membership that never
  // existed, and setRank makes several ranks write to the same
  // <prefix><rank> dump file, so all but one post-mortem is lost. Backends
  // that fill in Options::global_ranks_in_group (gloo, nccl, nccl2,
  // nccl-lazy, xccl) never get here; mpi, ucc, fake and out-of-tree plugins
  // do unless the caller supplied the mapping.
  const bool ranks_known = local_rank < global_ranks.size();
  if (!ranks_known && !recorders.empty()) {
    LOG(WARNING)
        << "FlightRecorderHook: no global rank mapping for process group "
        << pg_->getGroupName()
        << "; its collectives are recorded but the group's membership and "
           "this rank's dump file name are left unset.";
  }
  for (auto* recorder : recorders) {
    if (ranks_known) {
      // Every group this process belongs to maps its own rank back to the
      // same global rank, so attaching to several groups keeps writing the
      // same value and last-writer-wins is not a hazard. It only was while a
      // group-local rank could be fabricated above.
      auto global_rank = static_cast<int>(global_ranks[local_rank]);
      auto previous = recorder->getRank();
      if (previous >= 0 && previous != global_rank) {
        LOG(WARNING) << "FlightRecorderHook: global rank changed from "
                     << previous << " to " << global_rank
                     << "; dump files from this process will disagree.";
      }
      recorder->setRank(global_rank);
      recorder->record_pg_ranks(pg_name, global_ranks);
    }
    max_inflight_ = std::max(max_inflight_, recorder->max_entries_);
  }
}

const FlightRecorderHook::BackendTarget& FlightRecorderHook::targetFor(
    std::optional<c10::Device> device) const {
  if (device) {
    auto it = targets_.find(device->type());
    if (it != targets_.end()) {
      return it->second;
    }
  }
  // An op that names no device, e.g. one issued with empty tensor lists.
  return default_target_;
}

std::optional<bool> FlightRecorderHook::captureActive(
    std::optional<c10::Device> device) const {
  if (device) {
    return streamIsCapturing(*device);
  }
  // An op with no device of its own still went to one of the group's own
  // backends, and that is enough to answer this question -- if none of the
  // devices the group serves is on a capturing stream, then neither is this op,
  // whichever of them it went to.
  //
  // Not getBoundDeviceId(): it is only set when init_process_group was given a
  // device_id, and its index names the bound device rather than the one the
  // calling thread is capturing on. The unset index used here resolves to the
  // current device, which is where the capture is.
  if (targets_.empty()) {
    return std::nullopt;
  }
  for (const auto& [type, target] : targets_) {
    if (streamIsCapturing(c10::Device(type))) {
      return true;
    }
  }
  return false;
}

FlightRecorderHook::~FlightRecorderHook() {
  remove();
}

void FlightRecorderHook::remove() {
  // Nothing that calls into the backend runs under mutex_, unregistration
  // included. A backend hook may be executing on another thread right now,
  // blocked on mutex_, while the backend holds the lock that guards its own
  // hook table -- so unregistering under mutex_ is a lock-order inversion and
  // deadlocks. Detaching is therefore two steps: publish the removal by
  // clearing pg_ under the lock, which is what the hooks check, then unregister
  // with nothing held.
  c10::intrusive_ptr<ProcessGroup> pg;
  // Destroyed after the lock is released, with the Works it holds.
  std::map<int64_t, InflightOp> abandoned;
  std::vector<c10::intrusive_ptr<Work>> released;
  bool had_abort_hook = false;
  bool had_poller = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!pg_) {
      return;
    }
    pg = std::move(pg_);
    // Ops still in flight are simply abandoned -- they are never retired, so a
    // dump keeps reporting them as issued and never seen to finish, which is
    // all we know.
    abandoned.swap(inflight_);
    released.swap(released_works_);
    had_abort_hook = std::exchange(abort_hook_registered_, false);
    had_poller = std::exchange(polls_dump_signal_, false);
  }
  if (had_poller) {
    stopDumpSignalPoller(hook_id_);
  }
  pg->unregisterPreHook(hook_id_);
  pg->unregisterPostHook(hook_id_);
  if (had_abort_hook) {
    pg->unregisterAbortHook(hook_id_);
  }
}

std::optional<FlightRecorderHook::InflightOp> FlightRecorderHook::
    takeInflightLocked(int64_t op_id) {
  auto it = inflight_.find(op_id);
  if (it == inflight_.end()) {
    // Evicted, or the hook was removed.
    return std::nullopt;
  }
  auto op = std::move(it->second);
  inflight_.erase(it);
  return op;
}

void FlightRecorderHook::onResult(int64_t op_id, bool success) {
  // Runs on whichever thread published the result: a backend thread, a caller
  // of the Work's wait() or isCompleted(), or onPost() itself if the op had
  // already finished. Only the claim happens under mutex_; the recorder call
  // does not, for the same reason onPre's does not -- see the lock-order note.
  std::optional<InflightOp> op;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    op = takeInflightLocked(op_id);
    if (op && success && op_id > pg_status_->lastCompletedSeq) {
      // Results can be published out of issue order (several streams, or a
      // caller's wait() ahead of the watchdog), so keep the latest.
      pg_status_->lastCompletedSeq = op_id;
      pg_status_->lastCompletedWorkName = std::string(hookOpName(op->name));
    }
  }
  if (!op) {
    return;
  }
  // A failed or timed-out op stays un-retired, so a dump keeps saying it was
  // never seen to finish.
  if (success) {
    std::optional<float> duration;
    if (op->work) {
      try {
        duration = op->work->getDuration();
      } catch (const std::exception&) {
        // The backend's collectivesTimingEnabled() disagreed with its Work.
      }
    }
    op->recorder->retire_completed(
        op->trace_id.id, op->trace_id.reset_epoch, duration);
  }
  if (!op->work) {
    return;
  }
  // The caller may have dropped its handle, making this the last reference,
  // and this may be the backend's watchdog: destroying a Work's outputs there
  // can need the GIL or autograd state (stock ProcessGroupNCCL keeps outputs_
  // off its watchdog for the same reason). onPost releases it instead. If
  // remove() ran meanwhile it is released with the hook, possibly on this
  // thread.
  std::lock_guard<std::mutex> lock(mutex_);
  released_works_.push_back(std::move(op->work));
}

void FlightRecorderHook::onPre(const PreHookArgs& args) {
  if (isLifecycleOp(args.name)) {
    return;
  }
  auto device = opDevice(args);
  const auto& target = targetFor(device);
  auto* recorder = target.recorder;
  if (recorder == nullptr) {
    // The backend serving this op already records it natively.
    return;
  }
  if (!recorder->enabled_) {
    return;
  }
  // Not recorded under an active graph capture, nor when the hook cannot
  // establish that there is none. The collective does not run here, it runs at
  // replay, and its Work cannot be polled: querying a CUDA event recorded on a
  // capturing stream does not merely fail, it invalidates the capture, which
  // then surfaces from cudaStreamEndCapture nowhere near this code. An entry we
  // could never observe would also read as a collective that never finished,
  // i.e. as a hang. Stock ProcessGroupNCCL skips recording under capture too
  // (initWork's record flag follows whether the work can be enqueued for the
  // watchdog).
  //
  // So "unknown" defaults to "capturing": recording costs the user's graph,
  // while not recording costs one entry in the trace. That default only bites a
  // group that reports no device types at all, which cannot serve a collective
  // through the c10d ops in the first place.
  if (captureActive(device).value_or(true)) {
    return;
  }
  InflightOp op;
  op.recorder = recorder;
  op.name = args.name;
  op.timed = target.backend && target.backend->collectivesTimingEnabled();

  const bool is_p2p = isP2POp(args.name);
  size_t collective_seq = 0;
  size_t p2p_seq = 0;
  std::tuple<std::string, std::string> pg_name;
  int rank = 0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!pg_) {
      // remove() ran while this hook call was blocked on mutex_.
      return;
    }
    collective_seq = is_p2p ? collective_seq_ : ++collective_seq_;
    p2p_seq = is_p2p ? ++p2p_seq_ : p2p_seq_;
    pg_status_->lastEnqueuedSeq = static_cast<int64_t>(args.op_id);
    pg_status_->lastEnqueuedWorkName = std::string(hookOpName(args.name));
    pg_name = std::make_tuple(pg_->getGroupName(), pg_->getGroupDesc());
    rank = pg_->getRank();
  }

  // Recording happens outside mutex_ because recordWithResetEnabled() gathers
  // a traceback, which takes the GIL, and remove() blocks on mutex_ with the
  // GIL held -- see the lock-order note on mutex_. The price is that two
  // threads issuing collectives on one group can reach the recorder in a
  // different order than their sequence numbers; the analyzer keys off
  // collective_seq_id, not record order.
  //
  // No events are published. The hook owns none: completion comes from the op's
  // Work in the post-hook, and an event the hook recorded on the caller's
  // stream would say nothing about a collective the backend runs on a stream of
  // its own.
  const bool mirror_inputs =
      args.output_tensors.empty() && recordsInPlace(args.name);
  op.trace_id = recorder->recordWithResetEnabled(
      pg_id_,
      pg_name,
      collective_seq,
      p2p_seq,
      static_cast<size_t>(args.op_id),
      profilingName(args, target.name, rank),
      args.input_tensors,
      mirror_inputs ? args.input_tensors : args.output_tensors,
      /*start=*/nullptr,
      /*end=*/nullptr,
      target.options ? target.options->timeout : kBackendDefaultTimeout,
      pg_status_,
      is_p2p);

  // Destroyed after the lock is released, with the Works they hold.
  std::vector<InflightOp> evicted;
  std::lock_guard<std::mutex> lock(mutex_);
  if (!pg_) {
    // remove() ran while this entry was being recorded. Nothing to wait on any
    // more; the entry stays un-retired.
    return;
  }
  inflight_[args.op_id] = std::move(op);
  // An op whose work never completes -- a real hang -- must not grow this
  // without bound, and there is nothing to gain from waiting on an op whose
  // entry the ring buffer has already overwritten (retire_completed would no-op
  // on it), so the buffer's own capacity is the bound.
  while (inflight_.size() > max_inflight_) {
    auto oldest = inflight_.begin();
    evicted.push_back(std::move(oldest->second));
    inflight_.erase(oldest);
  }
}

void FlightRecorderHook::onAbort() {
  if (!dumpOnTimeout()) {
    return;
  }
  // Only the default backend's instance reaches disk: ProcessGroup routes
  // registerAbortHook to the default backend, so that is the one whose failure
  // we are reacting to. Stock is the same shape -- the only DebugInfoWriter
  // caller is ProcessGroupNCCL::dumpDebuggingInfo -- and it keeps a trace from
  // one backend out of another backend's dump file.
  if (default_target_.recorder == nullptr) {
    return;
  }
  // No mutex_ here. The abort hook fires from inside the backend, on a thread
  // that may hold backend locks, whereas onPre/onPost take mutex_ and then the
  // recorder's; keeping this path off mutex_ leaves that order intact.
  //
  // Dump before broadcasting: the broadcast can block until the store timeout.
  auto& hs = hookState();
  uint64_t generation = 0;
  {
    std::lock_guard<std::mutex> lock(hs.dump_mutex);
    generation = hs.arm_generation;
    // Ignore repeated ticks from a backend not rearmed since failing.
    if (failed_generation_ && *failed_generation_ != generation &&
        !rearmedSince(default_target_.backend, *failed_generation_)) {
      return;
    }
    failed_generation_ = generation;
    if (hs.dumped && (!global_store_ || hs.dump_signal_sent)) {
      return;
    }
  }
  dumpTraceOnce(
      default_target_.name,
      "collective failure",
      generation,
      DumpTrigger::Failure);
  broadcastDumpSignal(
      global_store_, default_target_.recorder->getRank(), generation);
}

void FlightRecorderHook::rearm(const Backend& backend) {
  auto& hs = hookState();
  {
    std::unique_lock<std::mutex> lock(hs.dump_mutex);
    // An in-flight broadcast landing after the baseline would read as a new
    // signal. Bounded: the caller may hold backend locks.
    const std::chrono::milliseconds bound{hs.dump_wait_ms.load()};
    if (!hs.broadcast_done.wait_for(
            lock, bound, [&hs] { return hs.broadcasts_in_flight == 0; })) {
      LOG(WARNING) << "FlightRecorderHook: dump signal broadcast still in "
                   << "flight after " << bound.count()
                   << " ms; this process may dump again when it lands.";
    }
  }
  while (true) {
    std::shared_ptr<DumpSignalPoller> state;
    {
      std::lock_guard<std::mutex> lock(hs.poller_mutex);
      state = hs.poller;
    }
    std::optional<int64_t> baseline;
    if (state) {
      try {
        baseline = readSignals(*state->store);
      } catch (const std::exception& e) {
        LOG(WARNING) << "FlightRecorderHook: cannot read dump signal count: "
                     << e.what();
      }
    }
    // Update arm_generation and the poller baseline under the same lock step so
    // no poll can read the new generation with an unrefreshed baseline.
    std::scoped_lock lock(hs.poller_mutex, hs.dump_mutex);
    if (hs.poller != state) {
      continue;
    }
    hs.dumped = false;
    const uint64_t generation = ++hs.arm_generation;
    hs.dump_signal_sent = false;
    hs.backend_armed[&backend] = generation;
    if (state) {
      std::lock_guard<std::mutex> state_lock(state->mutex);
      if (baseline && (!state->seen || *baseline > *state->seen)) {
        state->seen = baseline;
      }
      state->generation = generation;
    }
    return;
  }
}

void FlightRecorderHook::onPost(const PostHookArgs& args) {
  // Destroyed after the lock is released; see released_works_.
  std::vector<c10::intrusive_ptr<Work>> released;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    released.swap(released_works_);
    if (args.name == HookOpName::RECONFIGURE) {
      // Restart numbering so old and new members agree in the reconfigured
      // group; entries from before and after can share seq ids, which the FR
      // analyzer may misgroup in a dump spanning the reconfigure. Membership
      // is not republished: nccl2 does not update global_ranks_in_group on
      // reconfigure, so there is no current mapping.
      collective_seq_ = 0;
      p2p_seq_ = 0;
      return;
    }
    auto it = inflight_.find(args.op_id);
    if (it == inflight_.end()) {
      // Nothing was recorded for this op -- a lifecycle op, the backend
      // records natively, the op was issued under a graph capture, or the hook
      // was removed in between.
      return;
    }
    if (!args.work) {
      // Nothing was issued that we could point at (the hook contract allows a
      // null work), so the entry stays un-retired: the same honest report as
      // an op whose backend threw before the post-hook.
      inflight_.erase(it);
      return;
    }
    // The op is only *issued* at this point, so the entry stays un-retired
    // until the Work's result says it finished. The Work is kept only to read
    // its duration then.
    if (it->second.timed) {
      it->second.work = args.work;
    }
  }
  // With the lock dropped: both calls go into the backend, and the callback
  // runs inline if the op has already finished -- see the lock-order note.
  c10::intrusive_ptr<c10::ivalue::Future> result;
  // Asked first: Work types with no result future (e.g. ucc, mpi) would
  // otherwise throw for every op.
  if (args.work->hasFutureResult()) {
    try {
      result = args.work->getFutureResult();
    } catch (const c10::NotImplementedError&) {
      // The Work found it has none after all. Expected, so not a warning.
    } catch (const std::exception& e) {
      // Unexpected: retire this op at issue rather than fail the collective.
      // It will likely fail for every op, so warn once.
      if (!warned_future_result_.exchange(true)) {
        const auto* err = dynamic_cast<const c10::Error*>(&e);
        LOG(WARNING) << "FlightRecorderHook: getFutureResult failed: "
                     << (err ? err->what_without_backtrace() : e.what());
      }
    }
  }
  if (!result) {
    // Retired but not completed: nothing will ever tell this hook the op
    // finished, and an entry nothing retires reads as a hang, so retire it here
    // and leave it saying only what is known -- it was issued. No duration, and
    // "scheduled" rather than "completed".
    std::optional<InflightOp> op;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      op = takeInflightLocked(args.op_id);
    }
    if (op) {
      op->recorder->retire_id(
          op->trace_id.id,
          op->trace_id.reset_epoch,
          /*compute_duration=*/false);
    }
    return;
  }
  result->addCallback([weak = weak_from_this(),
                       op_id = args.op_id](c10::ivalue::Future& future) {
    // Fails once the hook is destroyed. Owners remove() it before dropping it,
    // so if this becomes the last reference the hook holds no Works, except
    // one whose result was being published during remove().
    auto self = weak.lock();
    if (!self) {
      return;
    }
    // An exception would escape into whoever completed the future, usually
    // the backend's watchdog.
    try {
      // A result that is not a WorkResult still says the op finished.
      self->onResult(
          op_id,
          !future.hasError() &&
              (!future.value().isInt() ||
               future.value().toInt() ==
                   static_cast<int64_t>(WorkResult::SUCCESS)));
    } catch (const c10::Error& e) {
      LOG(ERROR) << "FlightRecorderHook: cannot retire op " << op_id << ": "
                 << e.what_without_backtrace();
    } catch (const std::exception& e) {
      LOG(ERROR) << "FlightRecorderHook: cannot retire op " << op_id << ": "
                 << e.what();
    } catch (...) {
      LOG(ERROR) << "FlightRecorderHook: cannot retire op " << op_id;
    }
  });
}

} // namespace c10d
