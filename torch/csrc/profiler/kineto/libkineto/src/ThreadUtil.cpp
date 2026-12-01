/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "ThreadUtil.h"

#ifndef _WIN32
#include <pthread.h>
#ifndef _AIX
#include <sys/syscall.h>
#endif // _AIX
#include <unistd.h>
#else // _WIN32
#include <codecvt>
#include <locale>
#define WIN32_LEAN_AND_MEAN
#define NOGDI
#include <windows.h> // @manual
// windows.h has to come first. Don't alphabetize, clang-format.

#include <processthreadsapi.h> // @manual
#undef ERROR
#endif // _WIN32

#ifdef __ANDROID__
#include <sys/prctl.h>
#endif

#ifdef _AIX
#include <pthread.h>
#endif // _AIX

#include <fcntl.h>
#include <fmt/format.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace libkineto {

namespace {
thread_local int32_t _pid = 0;
thread_local int32_t _tid = 0;
thread_local int32_t _sysTid = 0;
} // namespace

#ifdef __linux__
int32_t pidNamespace(ino_t& ns) {
  int fd = open("/proc/self/ns/pid", O_RDONLY);

  if (fd == -1) {
    return -1;
  }

  struct stat self_stat{};
  int rc = fstat(fd, &self_stat);
  close(fd);
  if (rc == -1) {
    return -1;
  }
  ns = self_stat.st_ino;
  return 0;
}
#endif

int32_t processId(bool cache) {
  int32_t pid = 0;
  if (!_pid) {
#ifndef _WIN32
    pid = static_cast<int32_t>(getpid());
#else
    pid = static_cast<int32_t>(GetCurrentProcessId());
#endif
    if (cache) {
      _pid = pid;
    }
    return pid;
  }
  return _pid;
}

int32_t systemThreadId(bool cache) {
  int32_t sysTid = 0;
  if (!_sysTid) {
#ifdef __APPLE__
    uint64_t tid = 0;
    pthread_threadid_np(nullptr, &tid);
    sysTid = static_cast<int32_t>(tid);
#elif defined _WIN32
    sysTid = static_cast<int32_t>(GetCurrentThreadId());
#elif defined __FreeBSD__
    syscall(SYS_thr_self, &sysTid);
#elif defined _AIX
    sysTid = pthread_self();
#else
    sysTid = static_cast<int32_t>(syscall(SYS_gettid));
#endif
    if (cache) {
      _sysTid = sysTid;
    }
    return sysTid;
  }
  return _sysTid;
}

int32_t threadId() {
  if (!_tid) {
#ifdef __APPLE__
    uint64_t tid = 0;
    pthread_threadid_np(nullptr, &tid);
    _tid = static_cast<int32_t>(tid);
#elif defined _WIN32
    _tid = static_cast<int32_t>(GetCurrentThreadId());
#else
    pthread_t pth = pthread_self();
    auto* ptr = reinterpret_cast<int32_t*>(&pth);
    _tid = *ptr;
#endif
  }
  return _tid;
}

// Resets all cached Thread local state, this must be done on
// forks to prevent stale values from being retained.
void resetTLS() {
  _pid = 0;
  _tid = 0;
  _sysTid = 0;
}

namespace {
constexpr size_t kMaxThreadNameLength = 16;

constexpr const char* basename(const char* s, int off = 0) {
  return !s[off]      ? s
      : s[off] == '/' ? basename(&s[off + 1])
                      : basename(s, off + 1);
}
#if defined(_WIN32)
void* getKernel32Func(const char* procName) {
  return reinterpret_cast<void*>(
      GetProcAddress(GetModuleHandleA("KERNEL32.DLL"), procName));
}
#endif
} // namespace

bool setThreadName(const std::string& name) {
#ifdef __APPLE__
  return 0 == pthread_setname_np(name.c_str());
#elif defined _WIN32
  // Per
  // https://docs.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-setthreaddescription
  // Use runtime linking to set thread description
  static auto _SetThreadDescription =
      reinterpret_cast<decltype(&SetThreadDescription)>(
          getKernel32Func("SetThreadDescription"));
  if (!_SetThreadDescription) {
    return false;
  }
  std::wstring_convert<std::codecvt_utf8_utf16<wchar_t>> conv;
  std::wstring wname = conv.from_bytes(name);
  HRESULT hr = _SetThreadDescription(GetCurrentThread(), wname.c_str());
  return SUCCEEDED(hr);
#elif defined _AIX
  return 0;
#else
  return 0 == pthread_setname_np(pthread_self(), name.c_str());
#endif
}

std::string getThreadName() {
#ifdef _AIX
  return "Unknown";
#else
#ifndef _WIN32
  char buf[kMaxThreadNameLength];
  if (
#ifndef __ANDROID__
      pthread_getname_np(pthread_self(), buf, kMaxThreadNameLength) != 0
#else
      prctl(PR_GET_NAME, buf, kMaxThreadNameLength) != 0
#endif
  ) {
    return "Unknown";
  }
  return buf;
#else // _WIN32
  static auto _GetThreadDescription =
      reinterpret_cast<decltype(&GetThreadDescription)>(
          getKernel32Func("GetThreadDescription"));
  if (!_GetThreadDescription) {
    return "Unknown";
  }
  PWSTR data;
  HRESULT hr = _GetThreadDescription(GetCurrentThread(), &data);
  if (!SUCCEEDED(hr)) {
    return "";
  }
  std::wstring_convert<std::codecvt_utf8_utf16<wchar_t>> conv;
  std::string name = conv.to_bytes(data);
  LocalFree(data);
  return name;
#endif
#endif
}

// Linux:
// Extract process name from /proc/pid/cmdline. This does not have
// the 16 character limit that /proc/pid/status and /prod/pid/comm has.
std::string processName([[maybe_unused]] int32_t pid) {
#ifdef __linux__
  std::ifstream cmdfile(fmt::format("/proc/{}/cmdline", pid));
  std::string command;
  // Take argv[0] up to the first whitespace, as the old fscanf("%s") did.
  // setproctitle-style title rewrites can put the whole command line in
  // argv[0]. operator>> reads across the NUL separators; c_str() then stops at
  // argv[0]. Rewritten process titles may include arguments in the first
  // cmdline field.
  if (cmdfile >> command) {
    return basename(command.c_str());
  }
  // NOLINTNEXTLINE(performance-avoid-endl)
  std::cerr << "Failed to read process name for pid " << pid << std::endl;
#elif defined(_WIN32)
  constexpr BOOL inherit_handle =
      FALSE; // FALSE means the handle cannot be inherited by child processes
  const HANDLE process = OpenProcess(
      PROCESS_QUERY_LIMITED_INFORMATION,
      inherit_handle,
      static_cast<DWORD>(pid));
  if (process != nullptr) {
    std::wstring path(MAX_PATH, L'\0');
    DWORD size = 0;
    BOOL ok = FALSE;
    constexpr DWORD use_win32_path_format =
        0; // 0 means use the Win32 path format 1 means PROCESS_NAME_NATIVE
    while (true) {
      size = static_cast<DWORD>(path.size());
      ok = QueryFullProcessImageNameW(
          process, use_win32_path_format, path.data(), &size);
      if (ok || GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
        break;
      }
      path.resize(path.size() * 2);
    }
    CloseHandle(process);
    if (ok && size > 0) {
      path.resize(size);
      std::wstring_convert<std::codecvt_utf8_utf16<wchar_t>> conv;
      const std::string ret = conv.to_bytes(path);
      const auto sep = ret.find_last_of("\\/");
      return sep == std::string::npos ? ret : ret.substr(sep + 1);
    }
  }
  // NOLINTNEXTLINE(performance-avoid-endl)
  std::cerr << "Failed to read process name for pid " << pid << std::endl;
#endif
  return "";
}

// Max number of parent pids to collect, just for extra safeguarding.
constexpr int kMaxParentPids = 10;

// Return a pair of <parent_pid, command_of_current_pid>
static std::pair<int32_t, std::string> parentPidAndCommand(
    [[maybe_unused]] int32_t pid) {
#ifdef __linux__
  std::ifstream statfile(fmt::format("/proc/{}/stat", pid));
  if (!statfile.is_open()) {
    return std::make_pair(0, "");
  }
  std::string line;
  std::getline(statfile, line);
  // "<pid> (<comm>) <state> <ppid> ..."; comm may itself contain parentheses.
  const auto start_bracket_pos = line.find('(');
  const auto end_bracket_pos = line.rfind(')');
  const bool in_brackets = start_bracket_pos != std::string::npos &&
      end_bracket_pos != std::string::npos &&
      start_bracket_pos < end_bracket_pos;
  if (in_brackets) {
    char state = 0;
    int32_t parent_pid = 0;
    const bool parent_pid_parsed = static_cast<bool>(
        std::istringstream(line.substr(end_bracket_pos + 1)) >> state >>
        parent_pid);
    if (parent_pid_parsed) {
      return std::make_pair(
          parent_pid,
          line.substr(
              start_bracket_pos + 1, end_bracket_pos - start_bracket_pos - 1));
    }
  }
  // NOLINTNEXTLINE(performance-avoid-endl)
  std::cerr << "Failed to parse /proc/" << pid << "/stat" << std::endl;
  return std::make_pair(0, "");
#else
  return std::make_pair(0, "");
#endif
}

std::vector<std::pair<int32_t, std::string>> pidCommandPairsOfAncestors() {
  std::vector<std::pair<int32_t, std::string>> pairs;
  pairs.reserve(kMaxParentPids + 1);
  int32_t curr_pid = processId();
  // Usually we want to skip the root process (PID 1), but when running
  // inside a container the process itself has PID 1, so we need to include it
  for (int i = 0; i <= kMaxParentPids && (i == 0 || curr_pid > 1); i++) {
    std::pair<int32_t, std::string> ppid_and_comm =
        parentPidAndCommand(curr_pid);
    pairs.emplace_back(curr_pid, ppid_and_comm.second);
    curr_pid = ppid_and_comm.first;
  }
  return pairs;
}

} // namespace libkineto
