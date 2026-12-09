// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <torch/csrc/distributed/c10d/hooks/FlightRecorderHook.hpp>

#include <c10/core/Stream.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/util/CallOnce.h>
#include <c10/util/Exception.h>
#include <c10/util/ScopeExit.h>
#include <c10/util/thread_name.h>
#include <torch/csrc/distributed/c10d/PrefixStore.hpp>
#include <torch/csrc/distributed/c10d/TCPStore.hpp>

#include <algorithm>
#include <array>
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

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#include <csignal>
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

// A counter bumped once per broadcast. Not stock ProcessGroupNCCL's
// "exception_dump": that key is never cleared, and its heartbeat monitor kills
// the process on it, even over a failure the hooked backend survives.
constexpr const char* kDumpSignalKey = "fr_hook_dump_signal";

// Set after the counter reaches n, for the processes waiting on signal n:
// store waits return once a key exists, so they cannot wait on the counter.
std::string signalKey(int64_t n) {
  return c10::str(kDumpSignalKey, "/", n);
}

// At most one dump per process per arming, see dumpTraceOnce and rearm().
std::mutex dump_mutex;
bool dumped = false;
// Bumped by rearm(); a dump or broadcast decided before it is dropped.
std::atomic<uint64_t> arm_generation{0};
// This arming's failure was signalled, by us or a peer. Guarded by dump_mutex.
bool dump_signal_sent = false;
// arm_generation + 1 of the last arming with a dump written (0: none), and of
// the last with a dump the control plane must keep (the arming's own or a
// SIGTERM's, which have stack traces). `dumped` only records the attempt.
std::atomic<uint64_t> written_generation{0};
std::atomic<uint64_t> armed_dump_written_generation{0};
// When this arming's last dump that did not use up the arming was taken (a
// SIGTERM's the process may survive). Guarded by dump_mutex.
std::optional<std::chrono::steady_clock::time_point> local_dumped_at;
// For this long such a dump stands for the failure: it is not repeated, and a
// peer's signal or another SIGTERM is answered with it. Later failures dump
// afresh.
constexpr std::chrono::milliseconds kLocalDumpWindow{10000};

bool recentLocalDump() {
  return local_dumped_at &&
      std::chrono::steady_clock::now() - *local_dumped_at < kLocalDumpWindow;
}

// Never lowers `value`: an attempt abandoned in an older arming can finish
// after a newer dump was written.
void raiseTo(std::atomic<uint64_t>& value, uint64_t to) {
  auto current = value.load();
  while (current < to && !value.compare_exchange_weak(current, to)) {
  }
}
// Broadcast store add()s not yet returned. Guarded by dump_mutex.
size_t broadcasts_in_flight = 0;
std::condition_variable broadcast_done;
// When this process signalled this arming's failure (unset: it did not).
// Guarded by dump_mutex; see FlightRecorderHook::onFatalError.
std::optional<std::chrono::steady_clock::time_point> signal_sent_at;
// arm_generation of the last rearm() of each backend, and of every backend.
// Guarded by dump_mutex; see FlightRecorderHook::onAbort.
std::unordered_map<const Backend*, uint64_t> backend_armed;
uint64_t all_armed = 0;
// TORCH_FR_WAIT_TIMEOUT_DUMP_MILSEC as parsed by the last attach().
std::atomic<int> rearm_wait_ms{15 * 1000};

// Set once static destruction begins: a dump would read destroyed objects (env
// var names, the recorder registry).
std::atomic<bool> process_exiting{false};

// Constructed by the first attach(), after the recorder registry, so destroyed
// before it.
struct ProcessExitMark {
  ProcessExitMark() = default;
  ProcessExitMark(const ProcessExitMark&) = delete;
  ProcessExitMark& operator=(const ProcessExitMark&) = delete;
  ProcessExitMark(ProcessExitMark&&) = delete;
  ProcessExitMark& operator=(ProcessExitMark&&) = delete;
  ~ProcessExitMark() {
    process_exiting = true;
  }
};

// Dumps in progress, which atInterpreterExit() waits for. Leaked: a dump can
// still be running during static destruction.
struct DumpsInProgress {
  std::mutex mutex;
  std::condition_variable done;
  int count = 0;
};
DumpsInProgress& dumps_in_progress = *new DumpsInProgress();

bool rearmedSince(const Backend* backend, uint64_t generation) {
  if (all_armed > generation) {
    return true;
  }
  auto it = backend_armed.find(backend);
  return it != backend_armed.end() && it->second > generation;
}

// Bound on a SIGTERM dump's attempt with stack traces; see dumpTraceOnce.
constexpr std::chrono::milliseconds kSigtermStackTraceWait{5000};

// Whether SIGTERM's previous action is the default. If not (a preemption
// handler, say), the process may survive, so its dump does not use up the
// arming.
std::atomic<bool> sigterm_ends_process{true};

// Set by atInterpreterExit(). Dumps then skip stack traces: symbolizing takes
// the GIL, and Python ends a thread that takes it during finalization.
std::atomic<bool> interpreter_exiting{false};

bool dumpOnTimeout() {
  static const bool enabled = getCvarBool(TORCH_FR_DUMP_ON_TIMEOUT, true);
  return enabled;
}

enum class DumpTrigger {
  // An abort hook; peers are signalled after the dump.
  Failure,
  // Another rank's dump signal.
  PeerSignal,
  // See installSigtermDump.
  Sigterm,
};

// Dropped if rearm() ran since `generation`, so a stale failure cannot use up
// the next arming. A Sigterm the process may survive does not use up the
// arming; see kLocalDumpWindow.
void dumpTraceOnce(
    const std::string& backend,
    const std::string& reason,
    uint64_t generation,
    DumpTrigger trigger) {
  const bool consume = trigger == DumpTrigger::Failure ||
      trigger == DumpTrigger::PeerSignal ||
      (trigger == DumpTrigger::Sigterm && sigterm_ends_process.load());
  const bool signalled =
      trigger == DumpTrigger::PeerSignal || trigger == DumpTrigger::Sigterm;
  // At most one dump per arming: every dump targets the same file, and later
  // ones would overwrite the snapshot closest to the failure. Losers wait on
  // the mutex rather than return, so a thread about to ::abort() cannot end
  // the process with the trace half written.
  if (process_exiting.load()) {
    return;
  }
  std::lock_guard<std::mutex> lock(dump_mutex);
  if (dumped || generation != arm_generation ||
      (!consume && recentLocalDump())) {
    return;
  }
  if (signalled && recentLocalDump() && written_generation == generation + 1) {
    // Answered with the recent local dump; see kLocalDumpWindow.
    return;
  }

  // Try with stack traces under a bounded wait, then without, as stock
  // ProcessGroupNCCL does: symbolizing may need the GIL. Read before the dump
  // is claimed, as these throw on a malformed value.
  bool include_stack_traces = getCvarBool(TORCH_INCLUDE_STACK_TRACE, true) &&
      !interpreter_exiting.load();
  const auto only_active = getCvarBool(TORCH_INCLUDE_ONLY_ACTIVE, false);
  const std::chrono::milliseconds wait{
      getCvarInt(TORCH_FR_WAIT_TIMEOUT_DUMP_MILSEC, 15 * 1000)};
  // The launcher sends SIGKILL 30 s after SIGTERM: keep time for the retry.
  auto attempt_wait = include_stack_traces && trigger == DumpTrigger::Sigterm
      ? std::min(wait, kSigtermStackTraceWait)
      : wait;

  if (consume) {
    // One shot whatever the outcome: retrying a dump that already failed once
    // would just repeat itself on every watchdog tick.
    dumped = true;
  } else {
    local_dumped_at = std::chrono::steady_clock::now();
  }
  if (signalled && consume) {
    // Do not signal this failure again when detected here later, or peers
    // that already rearmed would dump it twice.
    dump_signal_sent = true;
  }
  LOG(ERROR) << "FlightRecorderHook: dumping trace on " << reason;
  {
    std::lock_guard<std::mutex> progress_lock(dumps_in_progress.mutex);
    ++dumps_in_progress.count;
  }
  auto in_progress = c10::make_scope_exit([]() noexcept {
    {
      std::lock_guard<std::mutex> progress_lock(dumps_in_progress.mutex);
      --dumps_in_progress.count;
    }
    dumps_in_progress.done.notify_all();
  });
  // See armed_dump_written_generation.
  const bool kept = consume || trigger == DumpTrigger::Sigterm;
  // ~future joins, so attempts that ran out of time are parked in a leaked
  // list instead of destroyed. At most two per dump.
  static auto* abandoned = new std::vector<std::future<void>>();
  while (true) {
    std::future<void> dump;
    try {
      dump = std::async(
          std::launch::async,
          [include_stack_traces, only_active, backend, generation, kept]() {
            try {
              if (!try_dump_fr_trace_file(
                      /*includeCollectives=*/true,
                      include_stack_traces,
                      only_active,
                      backend)) {
                // Recorder off, or no rank was ever set, which means nothing
                // was recorded either.
                LOG(ERROR) << "FlightRecorderHook: no trace to dump.";
              } else {
                // Also when the attempt was given up on: it did write.
                raiseTo(written_generation, generation + 1);
                if (kept) {
                  raiseTo(armed_dump_written_generation, generation + 1);
                }
              }
#if defined(__GLIBCXX__)
            } catch (abi::__forced_unwind&) {
              // Python ends a thread that takes the GIL during finalization
              // this way; swallowing it aborts the process.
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
    if (dump.wait_for(attempt_wait) == std::future_status::ready) {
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
      abandoned->push_back(std::move(dump));
      if (!include_stack_traces) {
        LOG(ERROR) << "FlightRecorderHook: trace dump did not finish within "
                   << attempt_wait.count() << " ms, giving up.";
        return;
      }
      LOG(ERROR) << "FlightRecorderHook: trace dump did not finish within "
                 << attempt_wait.count()
                 << " ms, retrying without stack traces. Set "
                    "TORCH_INCLUDE_STACK_TRACE=0 to skip the first attempt.";
    }
    include_stack_traces = false;
    attempt_wait = wait;
  }
}

void broadcastDumpSignal(
    const c10::intrusive_ptr<Store>& store,
    int rank,
    uint64_t generation) {
  {
    std::lock_guard<std::mutex> lock(dump_mutex);
    // A rearm() since the failure means it was dealt with.
    if (!store || dump_signal_sent || generation != arm_generation) {
      return;
    }
    dump_signal_sent = true;
    ++broadcasts_in_flight;
  }
  std::optional<std::string> error;
  std::optional<int64_t> signals;
  {
    // Always runs: a broadcast left in flight would stall every later rearm().
    auto done = c10::make_scope_exit([&]() noexcept {
      {
        std::lock_guard<std::mutex> lock(dump_mutex);
        // Let the next failure retry, unless rearm() ran since. Once counted,
        // the signal is sent: pollers see it, waiters at their timeout.
        if (generation == arm_generation) {
          if (signals) {
            signal_sent_at = std::chrono::steady_clock::now();
          } else {
            dump_signal_sent = false;
          }
        }
        --broadcasts_in_flight;
      }
      broadcast_done.notify_all();
    });
    // May block behind another thread's get() on the same client.
    try {
      signals = store->add(kDumpSignalKey, 1);
      store->set(signalKey(*signals), "");
    } catch (const std::exception& e) {
      error = e.what();
    } catch (...) {
      error = "unknown exception";
    }
  }
  if (error) {
    LOG(ERROR) << "FlightRecorderHook: rank " << rank
               << " cannot broadcast dump signal: " << *error;
  }
}

// One poller per process, while any hook that can dump is attached. Detached,
// not joined, on stop: remove() holds the GIL, which a poller mid-dump may
// wait on for stack traces.
struct DumpSignalPoller {
  DumpSignalPoller(
      c10::intrusive_ptr<Store> store,
      std::string backend,
      std::chrono::milliseconds interval)
      : store(std::move(store)),
        backend(std::move(backend)),
        interval(interval) {}
  const c10::intrusive_ptr<Store> store;
  const std::string backend;
  const std::chrono::milliseconds interval;
  std::mutex mutex;
  std::condition_variable cv;
  bool stop = false;
  // Signal count the next one has to exceed; unset until a read succeeds.
  std::optional<int64_t> seen;
  // arm_generation the baseline in `seen` was taken for.
  uint64_t generation = 0;
};

std::mutex poller_mutex;
size_t poller_refs = 0;
std::shared_ptr<DumpSignalPoller> poller;

// Not add(key, 0): on FileStore that appends to the file on every poll.
int64_t readSignals(Store& store) {
  if (!store.check({kDumpSignalKey})) {
    return 0;
  }
  const auto value = store.get(kDumpSignalKey);
  return std::stoll(std::string(value.begin(), value.end()));
}

// Synchronous, so a signal sent after attach() or rearm() returns is not taken
// as the baseline. Not under poller_mutex: with a Python store the read needs
// the GIL, which a concurrent remove() may hold.
void takeBaseline(DumpSignalPoller& state, uint64_t generation) {
  std::optional<int64_t> signals;
  try {
    signals = readSignals(*state.store);
  } catch (const std::exception& e) {
    // The poller takes it from its first successful read instead.
    LOG(WARNING) << "FlightRecorderHook: cannot read dump signal count: "
                 << e.what();
  }
  std::lock_guard<std::mutex> lock(state.mutex);
  // A concurrent rearm() of another group may have taken a newer one.
  if (generation < state.generation) {
    return;
  }
  state.seen = signals;
  state.generation = generation;
}

// Dumps if `signals` is past the baseline. Our own broadcast is dropped too:
// it follows our dump.
void onSignalCount(DumpSignalPoller& state, int64_t signals) {
  bool signaled = false;
  uint64_t generation = 0;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    generation = state.generation;
    signaled = state.seen && signals > *state.seen;
    if (!state.seen || signaled) {
      state.seen = signals;
    }
  }
  if (signaled) {
    dumpTraceOnce(
        state.backend,
        "dump signal from another rank",
        generation,
        DumpTrigger::PeerSignal);
  }
}

// A TCPStore connection of the poller's own, so its blocking waits do not
// hold up the group's store calls (a client runs one call at a time).
// Null for other stores, which poll.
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

// Waits for the next signal's key until stopped (returns false) or the store
// fails (returns true; the caller polls instead). A wait ends at the store's
// timeout and is then repeated.
bool waitForDumpSignals(DumpSignalPoller& state, Store& store) {
  const auto timeout = store.getTimeout() == Store::kNoTimeout
      ? std::chrono::milliseconds(-1) // forever
      : store.getTimeout();
  auto stopped = [&] {
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.stop || process_exiting.load() || interpreter_exiting.load();
  };
  while (!stopped()) {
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
          if (std::chrono::steady_clock::now() - start < state.interval) {
            std::unique_lock<std::mutex> lock(state.mutex);
            state.cv.wait_for(lock, state.interval, [&] { return state.stop; });
          }
        }
        if (stopped()) {
          break;
        }
      }
      onSignalCount(state, readSignals(store));
    } catch (const std::exception& e) {
      if (stopped()) {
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
  while (true) {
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
    if (state->cv.wait_for(
            lock, state->interval, [&] { return state->stop; })) {
      return;
    }
  }
}

void startDumpSignalPoller(
    c10::intrusive_ptr<Store> store,
    std::string backend,
    std::chrono::milliseconds interval) {
  std::shared_ptr<DumpSignalPoller> state;
  {
    std::lock_guard<std::mutex> lock(poller_mutex);
    if (poller_refs > 0) {
      ++poller_refs;
      return;
    }
    poller = state = std::make_shared<DumpSignalPoller>(
        std::move(store), std::move(backend), interval);
    poller_refs = 1;
  }
  // Only this hook's remove() can drop the count to zero, so the poller
  // cannot be stopped before it starts.
  takeBaseline(*state, arm_generation);
  try {
    std::thread(pollDumpSignal, std::move(state)).detach();
  } catch (...) {
    std::lock_guard<std::mutex> lock(poller_mutex);
    --poller_refs;
    poller = nullptr;
    throw;
  }
}

void stopDumpSignalPoller() {
  std::shared_ptr<DumpSignalPoller> state;
  {
    std::lock_guard<std::mutex> lock(poller_mutex);
    if (--poller_refs > 0) {
      return;
    }
    state = std::exchange(poller, nullptr);
  }
  // Null if starting the thread failed while another hook was attaching.
  if (!state) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(state->mutex);
    state->stop = true;
  }
  state->cv.notify_all();
}

#ifndef _WIN32
// Dump on SIGTERM. When a worker fails, launchers SIGTERM the others and
// SIGKILL them after a grace period (30 s). A worker blocked in a collective
// cannot run a Python handler, so without this its trace is lost.
//
// The handler only wakes a thread through a pipe. The thread dumps as for a
// peer's signal, without signalling other ranks, then restores the previous
// action and raises SIGTERM again (as torch/csrc/DataLoader.cpp does), so the
// process exits as it would have. SIGTERMs during the dump are dropped: SLURM
// sends two, and the default action would cut the file short.
// atInterpreterExit() holds a normal exit until the dump is done; os._exit()
// does not wait.
//
// Installed once per process by the first attach() that can dump, unless
// SIGTERM is ignored; a handler installed later replaces it. Not covered: a
// child forked without exec after attach(), and a natively recording device
// group (stock ProcessGroupNCCL) next to a hooked one, whose file this dump
// overwrites.
//
// Dumps the default backend of the last attached hook with abort hooks (the
// device group, not a gloo side group), else of the last attached hook.
struct SigtermDump {
  struct sigaction previous{};
  // Write end of the pipe the thread waits on.
  int wake_fd = -1;
  // A child forked without exec inherits the handler but not the thread.
  pid_t owner = 0;
  // Attached hooks that can dump, in attach order. Guarded by `mutex`.
  struct Candidate {
    int64_t hook_id;
    std::string backend;
    bool has_abort_hook;
  };
  std::vector<Candidate> candidates;
  // Used if no hook is attached any more.
  std::string last_backend;
  // Set by the handler, so lock-free (async-signal-safe).
  std::atomic<bool> received{false};
  // Guards candidates, last_backend and done (set once SIGTERM is re-raised).
  std::mutex mutex;
  std::condition_variable cv;
  bool done = false;
  // atInterpreterExit()'s bound on the dump.
  std::chrono::milliseconds exit_wait{0};
};
static_assert(std::atomic<bool>::is_always_lock_free);
// Leaked: a SIGTERM during static destruction must not find it destroyed.
SigtermDump& sigterm_dump = *new SigtermDump();
c10::once_flag sigterm_dump_once;

// Async-signal-safe calls only.
void onSigterm(int sig) {
  const int saved_errno = errno;
  if (::getpid() != sigterm_dump.owner) {
    // A forked child: delivered to the previous action on return.
    ::sigaction(SIGTERM, &sigterm_dump.previous, nullptr);
    ::kill(::getpid(), sig);
  } else if (!sigterm_dump.received.exchange(true)) {
    const char byte = 0;
    [[maybe_unused]] auto written = ::write(sigterm_dump.wake_fd, &byte, 1);
  }
  // Else a dump is in progress; the thread re-raises the signal when done.
  errno = saved_errno;
}

std::string sigtermDumpBackend() {
  std::lock_guard<std::mutex> lock(sigterm_dump.mutex);
  const auto& candidates = sigterm_dump.candidates;
  const auto it = std::find_if(
      candidates.rbegin(), candidates.rend(), [](const auto& candidate) {
        return candidate.has_abort_hook;
      });
  if (it != candidates.rend()) {
    return it->backend;
  }
  return candidates.empty() ? sigterm_dump.last_backend
                            : candidates.back().backend;
}

void sigtermDumpThread(int wait_fd) {
  c10::setThreadName("pt_fr_sigterm");
  char byte = 0;
  ssize_t n = 0;
  while ((n = ::read(wait_fd, &byte, 1)) != 1) {
    if (n < 0 && errno == EINTR) {
      continue;
    }
    return;
  }
  // Nothing may escape a detached thread, and the SIGTERM must be raised
  // whatever happened to the dump.
  try {
    dumpTraceOnce(
        sigtermDumpBackend(), "SIGTERM", arm_generation, DumpTrigger::Sigterm);
  } catch (const std::exception& e) {
    LOG(ERROR) << "FlightRecorderHook: no dump on SIGTERM: " << e.what();
  } catch (...) {
    LOG(ERROR) << "FlightRecorderHook: no dump on SIGTERM.";
  }
  // Restored here, not in the handler, so a SIGTERM during the dump does not
  // end the process mid-write.
  ::sigaction(SIGTERM, &sigterm_dump.previous, nullptr);
  ::kill(::getpid(), SIGTERM);
  {
    std::lock_guard<std::mutex> lock(sigterm_dump.mutex);
    sigterm_dump.done = true;
  }
  sigterm_dump.cv.notify_all();
}

void installSigtermDump(
    int64_t hook_id,
    const std::string& backend,
    bool has_abort_hook) {
  {
    std::lock_guard<std::mutex> lock(sigterm_dump.mutex);
    sigterm_dump.candidates.push_back({hook_id, backend, has_abort_hook});
    sigterm_dump.last_backend = backend;
  }
  c10::call_once(sigterm_dump_once, [&] {
    struct sigaction previous{};
    if (::sigaction(SIGTERM, nullptr, &previous) != 0) {
      return;
    }
    if (!(previous.sa_flags & SA_SIGINFO) && previous.sa_handler == SIG_IGN) {
      // The process chose to survive SIGTERM.
      return;
    }
    std::array<int, 2> fds{};
    if (::pipe(fds.data()) != 0) {
      LOG(WARNING) << "FlightRecorderHook: no dump on SIGTERM: pipe failed";
      return;
    }
    for (int fd : fds) {
      ::fcntl(fd, F_SETFD, FD_CLOEXEC);
    }
    ::fcntl(fds[1], F_SETFL, O_NONBLOCK);
    sigterm_dump.previous = previous;
    sigterm_dump.wake_fd = fds[1];
    sigterm_dump.owner = ::getpid();
    sigterm_ends_process =
        !(previous.sa_flags & SA_SIGINFO) && previous.sa_handler == SIG_DFL;
    // A dump waits for one in progress, then makes two attempts.
    const std::chrono::milliseconds wait{rearm_wait_ms.load()};
    sigterm_dump.exit_wait = 3 * wait + kSigtermStackTraceWait;
    try {
      std::thread(sigtermDumpThread, fds[0]).detach();
    } catch (const std::exception& e) {
      LOG(WARNING) << "FlightRecorderHook: no dump on SIGTERM: " << e.what();
      ::close(fds[0]);
      ::close(fds[1]);
      return;
    }
    struct sigaction action{};
    action.sa_handler = onSigterm;
    sigemptyset(&action.sa_mask);
    action.sa_flags = SA_RESTART;
    if (::sigaction(SIGTERM, &action, nullptr) != 0) {
      LOG(WARNING) << "FlightRecorderHook: no dump on SIGTERM: sigaction "
                   << "failed";
    }
  });
}

void uninstallSigtermDump(int64_t hook_id) {
  std::lock_guard<std::mutex> lock(sigterm_dump.mutex);
  auto& candidates = sigterm_dump.candidates;
  candidates.erase(
      std::remove_if(
          candidates.begin(),
          candidates.end(),
          [hook_id](const auto& c) { return c.hook_id == hook_id; }),
      candidates.end());
}
#endif
} // namespace

void FlightRecorderHook::atInterpreterExit() {
#ifndef _WIN32
  if (sigterm_dump.received.load() && ::getpid() == sigterm_dump.owner) {
    std::unique_lock<std::mutex> lock(sigterm_dump.mutex);
    sigterm_dump.cv.wait_for(
        lock, sigterm_dump.exit_wait, [] { return sigterm_dump.done; });
  }
#endif
  {
    // Also any other dump in progress, bounded by its two attempts.
    const std::chrono::milliseconds wait{rearm_wait_ms.load()};
    std::unique_lock<std::mutex> lock(dumps_in_progress.mutex);
    dumps_in_progress.done.wait_for(
        lock, 2 * wait, [] { return dumps_in_progress.count == 0; });
  }
  // After the waits, so those dumps still get stack traces.
  interpreter_exiting = true;
}

namespace {
// Without dump_mutex: a dump in progress holds it for up to two attempts.
bool hookDumpedLockFree() {
  return armed_dump_written_generation.load() == arm_generation.load() + 1;
}
} // namespace

bool flightRecorderHookDumped() {
  return hookDumpedLockFree();
}

bool runUnlessFlightRecorderHookDumped(const std::function<void()>& write) {
  std::lock_guard<std::mutex> lock(dump_mutex);
  if (hookDumpedLockFree()) {
    return false;
  }
  // The hook's dumps wait on dump_mutex, so the write is bounded like their
  // attempts and parked, not joined, if it runs over. Guarded by dump_mutex.
  static auto* abandoned = new std::vector<std::future<void>>();
  auto attempt = std::async(std::launch::async, [write]() { write(); });
  const std::chrono::milliseconds wait{rearm_wait_ms.load()};
  if (attempt.wait_for(wait) == std::future_status::ready) {
    attempt.get();
  } else {
    LOG(ERROR) << "FlightRecorderHook: on-demand trace dump did not finish "
               << "within " << wait.count() << " ms; not waiting for it.";
    abandoned->push_back(std::move(attempt));
  }
  return true;
}

std::shared_ptr<FlightRecorderHook> FlightRecorderHook::attach(
    c10::intrusive_ptr<ProcessGroup> pg,
    std::vector<uint64_t> global_ranks) {
  // Parsed here so a malformed value fails attach(), not the poller thread or
  // a reconfigure's rearm().
  const std::chrono::milliseconds poll_interval{
      std::max(getCvarInt(TORCH_FR_COORD_CHECK_MILSEC, 1000), 1)};
  rearm_wait_ms = getCvarInt(TORCH_FR_WAIT_TIMEOUT_DUMP_MILSEC, 15 * 1000);
  // Only validated here; the dump reads them again.
  getCvarBool(TORCH_INCLUDE_STACK_TRACE, true);
  getCvarBool(TORCH_INCLUDE_ONLY_ACTIVE, false);
  const bool dump_on_sigterm = getCvarBool(TORCH_FR_DUMP_ON_SIGTERM, false);
  auto hook = std::shared_ptr<FlightRecorderHook>(
      new FlightRecorderHook(std::move(pg), std::move(global_ranks)));
  // After the constructor built the recorder registry; see ProcessExitMark.
  static ProcessExitMark process_exit_mark;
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
    hook->abort_backend_ = hook->pg_->getDefaultBackend().get();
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
        hook->global_store_, hook->default_target_.name, poll_interval);
    hook->polls_dump_signal_ = true;
  }
#ifndef _WIN32
  if (dumpOnTimeout() && dump_on_sigterm &&
      hook->default_target_.recorder != nullptr) {
    installSigtermDump(
        hook->hook_id_,
        hook->default_target_.name,
        hook->abort_hook_registered_);
    hook->sigterm_candidate_ = true;
  }
#else
  (void)dump_on_sigterm;
#endif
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
    if (auto options = tryGetOptions(backend)) {
      target.timeout = options->timeout;
    }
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
  bool had_sigterm_candidate = false;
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
    had_sigterm_candidate = std::exchange(sigterm_candidate_, false);
  }
  if (had_poller) {
    stopDumpSignalPoller();
  }
#ifndef _WIN32
  if (had_sigterm_candidate) {
    uninstallSigtermDump(hook_id_);
  }
#else
  (void)had_sigterm_candidate;
#endif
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
  op.target = &target;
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
      target.timeout,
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
  uint64_t generation = 0;
  {
    std::lock_guard<std::mutex> lock(dump_mutex);
    generation = arm_generation;
    // nccl2 runs abort hooks until it reconfigures. After another backend's
    // rearm(), a backend not rearmed since its failure must not report that
    // failure as a new one.
    if (failed_generation_ && *failed_generation_ != generation &&
        !rearmedSince(abort_backend_, *failed_generation_)) {
      return;
    }
    failed_generation_ = generation;
  }
  dumpTraceOnce(
      default_target_.name,
      "collective failure",
      generation,
      DumpTrigger::Failure);
  broadcastDumpSignal(
      global_store_, default_target_.recorder->getRank(), generation);
}

bool FlightRecorderHook::onFatalError(const std::string& reason) {
  if (!dumpOnTimeout() || default_target_.recorder == nullptr) {
    return false;
  }
  // As onAbort, which may already have dumped and signalled this failure
  // (nccl2's blocking wait throws after running the abort hooks); then only
  // the wait is left.
  const uint64_t generation = arm_generation;
  dumpTraceOnce(default_target_.name, reason, generation, DumpTrigger::Failure);
  broadcastDumpSignal(
      global_store_, default_target_.recorder->getRank(), generation);
  // Once this process exits, the launcher stops the other ranks, likely
  // before they have read the signal and dumped. No wait if this process did
  // not signal: the ranks already dumped on another's signal.
  std::optional<std::chrono::steady_clock::time_point> until;
  {
    std::lock_guard<std::mutex> lock(dump_mutex);
    if (signal_sent_at && generation == arm_generation) {
      until = *signal_sent_at + std::chrono::milliseconds(rearm_wait_ms.load());
    }
  }
  if (until && *until > std::chrono::steady_clock::now()) {
    LOG(WARNING) << "FlightRecorderHook: waiting up to "
                 << std::chrono::duration_cast<std::chrono::milliseconds>(
                        *until - std::chrono::steady_clock::now())
                        .count()
                 << " ms for the other ranks to dump their traces "
                    "(TORCH_FR_WAIT_TIMEOUT_DUMP_MILSEC).";
    std::this_thread::sleep_until(*until);
  }
  return true;
}

void FlightRecorderHook::rearm() {
  rearm(nullptr);
}

void FlightRecorderHook::rearm(const Backend& backend) {
  rearm(&backend);
}

void FlightRecorderHook::rearm(const Backend* backend) {
  // Bump the generation before taking the baseline and reading `poller`, so a
  // signal from the failure just handled cannot trigger a second dump.
  uint64_t generation = 0;
  {
    std::unique_lock<std::mutex> lock(dump_mutex);
    dumped = false;
    local_dumped_at.reset();
    generation = ++arm_generation;
    dump_signal_sent = false;
    signal_sent_at.reset();
    if (backend) {
      backend_armed[backend] = generation;
    } else {
      all_armed = generation;
    }
    // An in-flight broadcast landing after the baseline would read as a new
    // signal. Bounded: the caller may hold backend locks.
    const std::chrono::milliseconds bound{rearm_wait_ms.load()};
    if (!broadcast_done.wait_for(
            lock, bound, [] { return broadcasts_in_flight == 0; })) {
      LOG(WARNING) << "FlightRecorderHook: dump signal broadcast still in "
                   << "flight after " << bound.count()
                   << " ms; this process may dump again when it lands.";
    }
  }
  std::shared_ptr<DumpSignalPoller> state;
  {
    std::lock_guard<std::mutex> lock(poller_mutex);
    state = poller;
  }
  if (state) {
    // This call's generation: a later concurrent rearm() must win.
    takeBaseline(*state, generation);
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
