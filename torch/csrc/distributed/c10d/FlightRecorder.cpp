#include <c10/util/FileSystem.h>
#include <c10/util/error.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <torch/csrc/distributed/c10d/FlightRecorderDetail.hpp>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <fstream>
#ifdef _WIN32
#include <io.h>
#include <process.h>
#else
#include <unistd.h>
#endif

namespace c10d {

namespace {
namespace fs = c10::filesystem;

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
    const size_t chunk = std::min<size_t>(data.size() - off, 1u << 30);
#ifdef _WIN32
    const auto n =
        _write(fd, data.data() + off, static_cast<unsigned int>(chunk));
#else
    const auto n = ::write(fd, data.data() + off, chunk);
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

enum class AtomicWriteResult {
  kWritten,
  kFallbackDirect,
  kFailed,
};

AtomicWriteResult writeTraceFileAtomic(
    const fs::path& target,
    const std::string& trace,
    int existing_mode) {
  static std::atomic<uint64_t> tmp_count{0};
#ifdef _WIN32
  const auto pid = _getpid();
#else
  const auto pid = ::getpid();
#endif
  const auto nonce = static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  const auto dir = target.parent_path();
  const auto base = target.filename().string();
#ifdef _WIN32
  (void)existing_mode;
#endif
  fs::path tmp;
  int fd = -1;
  for (int i = 0; i < 8; ++i) {
    tmp = dir /
        c10::str(
              ".",
              base,
              ".",
              pid,
              ".",
              nonce ^ tmp_count.fetch_add(1, std::memory_order_relaxed),
              ".tmp");
    const auto tmp_str = tmp.string();
#ifdef _WIN32
    fd = _open(
        tmp_str.c_str(),
        _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY | _O_NOINHERIT,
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
        existing_mode >= 0 ? static_cast<mode_t>(existing_mode) : 0666;
    fd = ::open(tmp_str.c_str(), flags, create_mode);
#endif
    if (fd >= 0) {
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
    const int open_err = errno;
    LOG(INFO) << "Unable to create temp file for Flight Recorder debug info "
              << target.string() << ": " << c10::utils::str_error(open_err)
              << "; falling back to direct write";
    return AtomicWriteResult::kFallbackDirect;
  }
  const bool wrote = writeAllFd(fd, trace);
  const int write_err = wrote ? 0 : errno;
#ifdef _WIN32
  const int close_rc = _close(fd);
#else
  const int close_rc = ::close(fd);
#endif
  const int close_err = close_rc == 0 ? 0 : errno;
  if (!wrote || close_rc != 0) {
    std::error_code remove_ec;
    fs::remove(tmp, remove_ec);
    // Do not fall back to a truncating direct write on I/O or ENOSPC errors:
    // keep any previous complete trace at `target` intact.
    LOG(ERROR) << "Error writing temp Flight Recorder debug info for "
               << target.string() << ": "
               << c10::utils::str_error(wrote ? close_err : write_err);
    return AtomicWriteResult::kFailed;
  }
  // Rename replaces `target` atomically against process kills/crashes; we omit
  // fsync to keep the abort/watchdog dump path bounded on network filesystems.
  std::error_code rename_ec;
  fs::rename(tmp, target, rename_ec);
  if (rename_ec) {
    std::error_code remove_ec;
    fs::remove(tmp, remove_ec);
    if (rename_ec == std::errc::no_space_on_device ||
        rename_ec == std::errc::io_error) {
      LOG(ERROR) << "Error renaming Flight Recorder debug info " << tmp.string()
                 << " to " << target.string() << ": " << rename_ec.message();
      return AtomicWriteResult::kFailed;
    }
    LOG(INFO) << "Unable to rename Flight Recorder debug info " << tmp.string()
              << " to " << target.string() << ": " << rename_ec.message()
              << "; falling back to direct write";
    return AtomicWriteResult::kFallbackDirect;
  }
  return AtomicWriteResult::kWritten;
}
} // namespace

void DebugInfoWriter::write(const std::string& trace) {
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
    return;
  }
  // Atomic replace only for regular or absent targets; write symlinks, pipes,
  // devices, or targets that failed stat directly rather than replacing them.
  const fs::path target(filename);
  std::error_code status_ec;
  const auto status = fs::symlink_status(target, status_ec);
  if (status.type() != fs::file_type::regular &&
      status.type() != fs::file_type::not_found) {
    if (writeTraceFile(filename, trace)) {
      LOG(INFO) << "Finished writing Flight Recorder debug info to "
                << filename;
    }
    return;
  }
  int existing_mode = -1;
#ifndef _WIN32
  if (status.type() == fs::file_type::regular &&
      status.permissions() != fs::perms::unknown) {
    existing_mode = static_cast<int>(status.permissions() & fs::perms::all);
  }
#endif
  const auto res = writeTraceFileAtomic(target, trace, existing_mode);
  if (res == AtomicWriteResult::kWritten ||
      (res == AtomicWriteResult::kFallbackDirect &&
       writeTraceFile(filename, trace))) {
    LOG(INFO) << "Finished writing Flight Recorder debug info to " << filename;
  }
}

DebugInfoWriter& DebugInfoWriter::getWriter(int rank) {
  if (writer_ == nullptr) {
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
    auto cacheDirPath = std::filesystem::path(cacheRoot + "/torch");
    // Create the .cache directory if it doesn't exist
    c10::filesystem::create_directories(cacheDirPath);
    auto defaultLocation = cacheDirPath / "comm_lib_trace_rank_";

    // For internal bc compatibility, we keep the old the ENV check.
    std::string fileNamePrefix = getCvarString(
        {"TORCH_FR_DUMP_TEMP_FILE", "TORCH_NCCL_DEBUG_INFO_TEMP_FILE"},
        defaultLocation.string().c_str());
    bool useDynamicFileName =
        getCvarBool({"TORCH_FR_DUMP_DYNAMIC_FILE_NAME"}, false);
    // Using std::unique_ptr here to auto-delete the writer object
    // when the pointer itself is destroyed.
    std::unique_ptr<DebugInfoWriter> writerPtr(
        new DebugInfoWriter(fileNamePrefix, rank, useDynamicFileName));
    DebugInfoWriter::registerWriter(std::move(writerPtr));
  }
  return *writer_;
}

void DebugInfoWriter::registerWriter(std::unique_ptr<DebugInfoWriter> writer) {
  if (hasWriterRegistered_.load()) {
    TORCH_WARN_ONCE(
        "DebugInfoWriter has already been registered, and since we need the writer to stay "
        "outside ProcessGroup, user needs to ensure that this extra registration is indeed needed. "
        "And we will only use the last registered writer.");
  }
  hasWriterRegistered_.store(true);
  writer_ = std::move(writer);
}

std::unique_ptr<DebugInfoWriter> DebugInfoWriter::writer_ = nullptr;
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
  static std::mutex mutex;
  static std::unordered_map<std::string, FlightRecorder<c10::Event>*> registry;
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

void dump_fr_trace_file(
    int rank,
    bool includeCollectives,
    bool includeStackTraces,
    bool onlyActive,
    const std::string& backend) {
  // Serialize writes so concurrent dumps cannot interleave into the same
  // file, but take the trace before locking: dump() can block on device APIs
  // and must not hold up an unrelated caller.
  static std::mutex writeDebugInfoMutex;
  auto trace = dump_fr_trace(
      includeCollectives, includeStackTraces, onlyActive, backend);
  std::lock_guard<std::mutex> lock(writeDebugInfoMutex);
  DebugInfoWriter& writer = DebugInfoWriter::getWriter(rank);
  LOG(INFO) << "Dumping Flight Recorder trace to " << writer.getWriterTarget();
  writer.write(trace);
}

bool try_dump_fr_trace_file(
    bool includeCollectives,
    bool includeStackTraces,
    bool onlyActive,
    const std::string& backend) {
  auto* recorder = getFlightRecorder(backend);
  int rank = recorder->getRank();
  if (!recorder->enabled_ || rank < 0) {
    return false;
  }
  dump_fr_trace_file(
      rank, includeCollectives, includeStackTraces, onlyActive, backend);
  return true;
}

void reset_fr_trace(const std::string& backend) {
  getFlightRecorder(backend)->reset_all();
}
} // namespace c10d
