#include <c10/util/FileSystem.h>
#include <c10/util/env.h>
#include <c10/util/error.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <torch/csrc/distributed/c10d/FlightRecorderDetail.hpp>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <fstream>
#include <typeinfo>
#include <vector>
#ifdef _WIN32
#include <io.h>
#include <process.h>
#else
#include <unistd.h>
#endif

namespace c10d {

namespace {
namespace fs = c10::filesystem;

// Intentionally leaked: background dumps may hold a reference across teardown
// or writer rotation.
struct DefaultWriterState {
  std::mutex mutex;
  DebugInfoWriter* active = nullptr;
  std::vector<DebugInfoWriter*> retired;
  bool auto_registered = false;
  bool dynamic = false;
  int64_t attempt = 0;
};

DefaultWriterState& defaultWriterState() {
  static auto& state = *new DefaultWriterState();
  return state;
}

struct CachedRestartAttempt {
  std::mutex mutex;
  std::string run_id;
  int64_t attempt = 0;
};

CachedRestartAttempt& cachedRestartAttempt() {
  static auto& state = *new CachedRestartAttempt();
  return state;
}

std::atomic<uint64_t> hook_arm_generation{0};
std::atomic<uint64_t> hook_dump_kept_generation{0};

bool writeTraceFile(const std::string& path, const std::string& trace) {
  std::ofstream file(path, std::ios::binary);
  if (!file.is_open()) {
    LOG(ERROR) << "Error opening file for writing Flight Recorder debug info: "
               << path;
    return false;
  }
  file.write(trace.data(), static_cast<std::streamsize>(trace.size()));
  file.close();
  if (file.fail()) {
    LOG(ERROR) << "Error writing Flight Recorder debug info to file: " << path;
    return false;
  }
  return true;
}

bool writeAllFd(int fd, const std::string& data) {
  for (size_t off = 0; off < data.size();) {
#ifdef _WIN32
    const auto n = _write(
        fd,
        data.data() + off,
        static_cast<unsigned int>(
            std::min<size_t>(data.size() - off, 1u << 30)));
#else
    const auto n = ::write(fd, data.data() + off, data.size() - off);
#endif
    if (n <= 0) {
      if (n < 0 && errno == EINTR) {
        continue;
      }
      if (n == 0) {
        errno = EIO;
      }
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

bool writeUniqueTempFile(
    const fs::path& target,
    const std::string& trace,
    std::string& out_tmp,
    bool& created,
    int existing_mode = -1) {
  static std::atomic<uint64_t> tmp_count{0};
#ifdef _WIN32
  const auto pid = _getpid();
#else
  const auto pid = ::getpid();
#endif
  const uint64_t nonce =
      static_cast<uint64_t>(
          std::chrono::steady_clock::now().time_since_epoch().count()) ^
      (static_cast<uint64_t>(pid) << 32);
  const auto dir = target.parent_path();
  const auto base = target.filename().string();
  int fd = -1;
  for (int i = 0; i < 8; ++i) {
    out_tmp =
        (dir /
         c10::str(".", base, ".", pid, ".", nonce ^ (tmp_count++ + i), ".tmp"))
            .string();
#ifdef _WIN32
    (void)existing_mode;
    fd = _open(
        out_tmp.c_str(),
        _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY,
        _S_IREAD | _S_IWRITE);
#else
    int flags = O_WRONLY | O_CREAT | O_EXCL;
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const mode_t create_mode =
        existing_mode >= 0 ? static_cast<mode_t>(existing_mode & 0777) : 0666;
    fd = ::open(out_tmp.c_str(), flags, create_mode);
#endif
    if (fd >= 0) {
      created = true;
#ifndef _WIN32
      if (existing_mode >= 0) {
        // Restore exact permission bits of an existing target despite umask.
        (void)::fchmod(fd, create_mode);
      }
#endif
      break;
    }
    if (errno != EEXIST) {
      break;
    }
  }
  if (fd < 0) {
    LOG(WARNING) << "Error creating temp file for Flight Recorder debug info "
                 << target.string() << ": " << c10::utils::str_error(errno);
    return false;
  }
  const bool wrote = writeAllFd(fd, trace);
  const int write_err = wrote ? 0 : errno;
#ifdef _WIN32
  const int close_rc = _close(fd);
#else
  const int close_rc = ::close(fd);
#endif
  if (!wrote || close_rc != 0) {
    LOG(WARNING) << "Error writing temp Flight Recorder debug info for "
                 << target.string() << ": "
                 << c10::utils::str_error(wrote ? errno : write_err);
    return false;
  }
  return true;
}
} // namespace

void DebugInfoWriter::write(const std::string& trace) {
  writeChecked(trace);
}

bool DebugInfoWriter::writeChecked(const std::string& trace) {
  std::string filename = filename_;
  if (enable_dynamic_filename_) {
    LOG(INFO) << "Writing Flight Recorder debug info to a dynamic file name";
    filename = c10::str(getCvarString({"TORCH_FR_DUMP_TEMP_FILE"}, ""));
  } else {
    LOG(INFO) << "Writing Flight Recorder debug info to a static file name";
  }
  if (filename.empty()) {
    LOG(ERROR)
        << "Error opening file for writing Flight Recorder debug info: empty filename";
    return false;
  }
  // Atomic replace for regular files; write non-regular paths directly.
  const fs::path target(filename);
  std::error_code ec;
  const auto status = fs::symlink_status(target, ec);
  if (fs::exists(status) && !fs::is_regular_file(status)) {
    const bool ok = writeTraceFile(filename, trace);
    if (ok) {
      LOG(INFO) << "Finished writing Flight Recorder debug info to "
                << filename;
    }
    return ok;
  }
  int existing_mode = -1;
#ifndef _WIN32
  if (fs::is_regular_file(status) &&
      status.permissions() != fs::perms::unknown) {
    existing_mode = static_cast<int>(status.permissions() & fs::perms::all);
  }
#endif
  std::string tmp;
  bool created = false;
  bool ok = writeUniqueTempFile(target, trace, tmp, created, existing_mode);
  if (ok) {
    fs::rename(tmp, target, ec);
    if (ec) {
      LOG(WARNING) << "Error renaming Flight Recorder debug info " << tmp
                   << " to " << filename << ": " << ec.message();
      ok = false;
    }
  }
  if (!ok) {
    if (created) {
      fs::remove(tmp, ec);
    }
    LOG(WARNING) << "Atomic write of Flight Recorder debug info to " << filename
                 << " failed; falling back to direct write";
    ok = writeTraceFile(filename, trace);
  }
  if (ok) {
    LOG(INFO) << "Finished writing Flight Recorder debug info to " << filename;
  }
  return ok;
}

DebugInfoWriter& DebugInfoWriter::getWriter(int rank) {
  auto& state = defaultWriterState();
  std::lock_guard<std::mutex> lock(state.mutex);
  const auto attempt = detail::getRestartAttempt();
  if (state.active == nullptr ||
      (state.auto_registered && !state.dynamic && attempt != state.attempt)) {
// Attempt to write to running user's HOME directory cache folder - if it
// exists.
#ifdef _WIN32
    const char* cacheHome = nullptr;
#else
    // Uses XDG_CACHE_HOME if it's set
    const char* cacheHome = std::getenv("XDG_CACHE_HOME");
#endif
    std::string cacheRoot;
    if (cacheHome) {
      cacheRoot = cacheHome;
    } else {
      cacheRoot = getCvarString({"HOME"}, "/tmp") + "/.cache";
    }
    auto cacheDirPath = c10::filesystem::path(cacheRoot + "/torch");
    // Create the .cache directory if it doesn't exist
    c10::filesystem::create_directories(cacheDirPath);
    auto defaultLocation = cacheDirPath / "comm_lib_trace_rank_";

    // For internal bc compatibility, we keep the old the ENV check.
    std::string fileNamePrefix = getCvarString(
        {"TORCH_FR_DUMP_TEMP_FILE", "TORCH_NCCL_DEBUG_INFO_TEMP_FILE"},
        defaultLocation.string().c_str());
    bool useDynamicFileName =
        getCvarBool({"TORCH_FR_DUMP_DYNAMIC_FILE_NAME"}, false);
    // Prefix restarted attempts (restart<n>.) to avoid overwriting attempt 0.
    if (attempt > 0 && !useDynamicFileName) {
      const fs::path path(fileNamePrefix);
      fileNamePrefix =
          (path.parent_path() /
           c10::str("restart", attempt, ".", path.filename().string()))
              .string();
    }
    if (state.active != nullptr) {
      state.retired.push_back(state.active);
    }
    state.active =
        new DebugInfoWriter(fileNamePrefix, rank, useDynamicFileName);
    hasWriterRegistered_.store(true);
    state.auto_registered = true;
    state.dynamic = useDynamicFileName;
    state.attempt = attempt;
  }
  return *state.active;
}

void DebugInfoWriter::registerWriter(std::unique_ptr<DebugInfoWriter> writer) {
  auto& state = defaultWriterState();
  std::lock_guard<std::mutex> lock(state.mutex);
  if (hasWriterRegistered_.load()) {
    TORCH_WARN_ONCE(
        "DebugInfoWriter has already been registered, and since we need the writer to stay "
        "outside ProcessGroup, user needs to ensure that this extra registration is indeed needed. "
        "And we will only use the last registered writer.");
  }
  hasWriterRegistered_.store(true);
  state.auto_registered = false;
  state.dynamic = false;
  if (state.active != nullptr) {
    state.retired.push_back(state.active);
  }
  state.active = writer.release();
}

std::atomic<bool> DebugInfoWriter::hasWriterRegistered_(false);

template <>
float getDurationFromEvent<c10::Event>(
    c10::Event& startEvent,
    c10::Event& endEvent) {
  TORCH_CHECK(
      endEvent.query(),
      "getDurationFromEvent can only be called after the end event has completed.");
  return static_cast<float>(startEvent.elapsedTime(endEvent));
}

// For any third party library that uses the flight recorder, if one wants to
// use an Event type other than c10::Event, one also needs to registers here to
// avoid linking errors.
template struct FlightRecorder<c10::Event>;

FlightRecorder<c10::Event>* getFlightRecorder(const std::string& backend) {
  if (backend.empty() || backend == kDefaultFRBackend) {
    return FlightRecorder<c10::Event>::get();
  }
  // Intentionally leaked: background dumps may run during static teardown.
  static auto& mutex = *new std::mutex();
  static auto& registry =
      *new std::unordered_map<std::string, FlightRecorder<c10::Event>*>();
  std::lock_guard<std::mutex> lock(mutex);
  auto& instance = registry[backend];
  if (instance == nullptr) {
    // Intentionally leaked on exit, like FlightRecorder::get(): entries hold
    // Python state that may already have been destructed.
    instance = new FlightRecorder<c10::Event>();
  }
  return instance;
}

bool recordsFlightRecorderNatively(const std::string& backend) {
  return backend == "nccl" || backend == "xccl";
}

std::string dump_fr_trace(
    bool includeCollectives,
    bool includeStackTraces,
    bool onlyActive,
    const std::string& backend) {
  return getFlightRecorder(backend)->dump(
      std::unordered_map<
          std::string,
          std::unordered_map<std::string, std::string>>{},
      includeCollectives,
      includeStackTraces,
      onlyActive);
}

std::string dump_fr_trace_json(
    bool includeCollectives,
    bool onlyActive,
    const std::string& backend) {
  return getFlightRecorder(backend)->dump_json(
      std::unordered_map<
          std::string,
          std::unordered_map<std::string, std::string>>{},
      includeCollectives,
      onlyActive);
}

namespace detail {
int64_t getRestartAttempt() {
  int64_t attempt = 0;
  if (const auto env = c10::utils::get_env("TORCHELASTIC_RESTART_COUNT")) {
    try {
      size_t end = 0;
      const auto parsed = std::stoll(*env, &end);
      if (end == env->size() && parsed > 0) {
        attempt = parsed;
      }
    } catch (const std::exception& e) {
      VLOG(1) << "Ignoring invalid TORCHELASTIC_RESTART_COUNT=" << *env << ": "
              << e.what();
    }
  }
  const auto run_id = c10::utils::get_env("TORCHELASTIC_RUN_ID");
  if (run_id && !run_id->empty()) {
    auto& cache = cachedRestartAttempt();
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.run_id == *run_id) {
      attempt = std::max(attempt, cache.attempt);
    }
  }
  return attempt;
}

void setRestartAttempt(const std::string& run_id, int64_t attempt) {
  auto& cache = cachedRestartAttempt();
  std::lock_guard<std::mutex> lock(cache.mutex);
  if (cache.run_id == run_id) {
    cache.attempt = std::max(cache.attempt, attempt);
  } else {
    cache.run_id = run_id;
    cache.attempt = std::max<int64_t>(0, attempt);
  }
}

namespace {
void updateMax(std::atomic<uint64_t>& target, uint64_t value) {
  auto cur = target.load();
  while (cur < value && !target.compare_exchange_weak(cur, value)) {
  }
}
} // namespace

void setHookArmGeneration(uint64_t generation) {
  updateMax(hook_arm_generation, generation);
}

void markHookDumpKept(uint64_t generation) {
  updateMax(hook_dump_kept_generation, generation + 1);
}

bool flightRecorderHookDumped() {
  const auto kept = hook_dump_kept_generation.load();
  return kept > hook_arm_generation.load();
}

bool dump_fr_trace_file(
    int rank,
    bool includeCollectives,
    bool includeStackTraces,
    bool onlyActive,
    const std::string& backend,
    const FrDumpOptions& options) {
  // Serialize writes so concurrent dumps cannot interleave into the same
  // file, but take the trace before locking: dump() can block on device APIs
  // and must not hold up an unrelated caller.
  // Intentionally leaked: background dumps may run during static teardown.
  static auto& writeDebugInfoMutex = *new std::mutex();
  auto trace = dump_fr_trace(
      includeCollectives, includeStackTraces, onlyActive, backend);
  std::lock_guard<std::mutex> lock(writeDebugInfoMutex);
  if (options.skipIfHookDumped && flightRecorderHookDumped()) {
    LOG(INFO) << "Flight Recorder hook already dumped for " << backend
              << " meanwhile; kept that dump";
    return false;
  }
  if (options.shouldWrite && !options.shouldWrite()) {
    LOG(INFO) << "Skipping stale Flight Recorder dump for " << backend;
    return false;
  }
  DebugInfoWriter& writer = DebugInfoWriter::getWriter(rank);
  LOG(INFO) << "Dumping Flight Recorder trace to " << writer.getWriterTarget();
  bool wrote = true;
  if (typeid(writer) == typeid(DebugInfoWriter)) {
    wrote = writer.writeChecked(trace);
  } else {
    writer.write(trace);
  }
  if (wrote && options.onWritten) {
    options.onWritten();
  }
  return wrote;
}

bool try_dump_fr_trace_file(
    bool includeCollectives,
    bool includeStackTraces,
    bool onlyActive,
    const std::string& backend,
    const FrDumpOptions& options) {
  auto* recorder = getFlightRecorder(backend);
  int rank = recorder->getRank();
  if (!recorder->enabled_ || rank < 0) {
    return false;
  }
  return dump_fr_trace_file(
      rank,
      includeCollectives,
      includeStackTraces,
      onlyActive,
      backend,
      options);
}
} // namespace detail

void dump_fr_trace_file(
    int rank,
    bool includeCollectives,
    bool includeStackTraces,
    bool onlyActive,
    const std::string& backend) {
  detail::dump_fr_trace_file(
      rank, includeCollectives, includeStackTraces, onlyActive, backend, {});
}

bool try_dump_fr_trace_file(
    bool includeCollectives,
    bool includeStackTraces,
    bool onlyActive,
    const std::string& backend) {
  return detail::try_dump_fr_trace_file(
      includeCollectives, includeStackTraces, onlyActive, backend, {});
}

void reset_fr_trace(const std::string& backend) {
  getFlightRecorder(backend)->reset_all();
}
} // namespace c10d
