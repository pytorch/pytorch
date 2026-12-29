// Preloaded behind the ASAN runtime. Logs mappings, thread stacks and signal
// stacks, and watches the last page of Python's 1 MB arenas for the float
// pairs seen in the test_linalg crashes. Dumps the history of the region.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#define MB (1UL << 20)
#define NEVENTS (1 << 18)
#define NARENAS 65536

typedef struct {
  double t;
  const char* kind;
  uintptr_t addr, len, caller;
  int tid, extra;
} Event;

static Event events[NEVENTS];
static atomic_uint nevents;
static _Atomic uintptr_t arenas[NARENAS];
static atomic_uint narenas;
static atomic_int dumps;
static int enabled;
static int outfd = 2;
static const uint64_t patterns[] = {
    0x3f4afe14c048c97bUL, 0xbe07a6913e7d6a1dUL, 0x3ddda126bd6f0603UL, 0xbe365af33eb20f40UL};

static double now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void out(const char* fmt, ...) {
  char buf[1024];
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  if (n > (int)sizeof buf - 1) n = sizeof buf - 1;
  if (write(outfd, buf, n) < 0) return;
}

static void record(const char* kind, uintptr_t addr, uintptr_t len, void* caller, int extra) {
  unsigned i = atomic_fetch_add(&nevents, 1);
  events[i % NEVENTS] =
      (Event){now(), kind, addr, len, (uintptr_t)caller, (int)syscall(SYS_gettid), extra};
}

static int safe_read(uintptr_t addr, void* dst, size_t len) {
  struct iovec l = {dst, len}, r = {(void*)addr, len};
  return process_vm_readv(getpid(), &l, 1, &r, 1, 0) == (ssize_t)len;
}

static const char* where(uintptr_t pc, char* buf, size_t n) {
  Dl_info d;
  if (pc && dladdr((void*)pc, &d) && d.dli_fname) {
    const char* base = strrchr(d.dli_fname, '/');
    snprintf(buf, n, "%s+0x%lx %s", base ? base + 1 : d.dli_fname, pc - (uintptr_t)d.dli_fbase,
             d.dli_sname ? d.dli_sname : "");
  } else {
    snprintf(buf, n, "?");
  }
  return buf;
}

static void dump_region(uintptr_t end, const char* why) {
  static uint64_t page[1024];
  char name[256];
  const char* test = getenv("PYTEST_CURRENT_TEST");
  out("\nMONITOR %s: region end 0x%lx t=%.3f test=%s\n", why, end, now(), test ? test : "-");
  if (safe_read(end - 4096, page, 4096)) {
    for (int i = 0; i < 512; i += 4) {
      float* f = (float*)&page[i];
      out("MONITOR -0x%03x %016lx %016lx %016lx %016lx | %g %g %g %g %g %g %g %g\n", 4096 - i * 8,
          page[i], page[i + 1], page[i + 2], page[i + 3], f[0], f[1], f[2], f[3], f[4], f[5], f[6],
          f[7]);
    }
  }
  unsigned n = atomic_load(&nevents), first = n > NEVENTS ? n - NEVENTS : 0;
  for (unsigned i = first; i < n; i++) {
    Event* e = &events[i % NEVENTS];
    int always = !strncmp(e->kind, "sig", 3);
    if (always || (e->addr < end + 2 * MB && e->addr + e->len + 2 * MB > end))
      out("MONITOR event t=%.3f tid=%d %s 0x%lx-0x%lx extra=%d from %s\n", e->t, e->tid, e->kind,
          e->addr, e->addr + e->len, e->extra, where(e->caller, name, sizeof name));
  }
  FILE* maps = fopen("/proc/self/maps", "r");
  char line[512];
  while (maps && fgets(line, sizeof line, maps)) {
    uintptr_t lo, hi;
    if (sscanf(line, "%lx-%lx", &lo, &hi) == 2 && lo < end + 16 * MB && hi + 16 * MB > end)
      out("MONITOR map %s", line);
  }
  if (maps) fclose(maps);
}

static int corrupted(uintptr_t end) {
  uint64_t page[512];
  if (!safe_read(end - 4096, page, 4096)) return 0;
  for (int i = 0; i < 512; i++)
    for (unsigned p = 0; p < sizeof patterns / sizeof *patterns; p++)
      // The low half may have been decremented as a refcount.
      if ((page[i] >> 32) == (patterns[p] >> 32) &&
          (uint32_t)(patterns[p] - page[i] + 64) < 128)
        return 1;
  return 0;
}

static void scan(const char* why) {
  unsigned n = atomic_load(&narenas);
  for (unsigned i = 0; i < n && i < NARENAS; i++) {
    uintptr_t base = atomic_load(&arenas[i]);
    if (base && corrupted(base + MB)) {
      atomic_store(&arenas[i], 0);
      if (atomic_fetch_add(&dumps, 1) < 4) dump_region(base + MB, why);
    }
  }
}

static void* watch(void* arg) {
  (void)arg;
  for (;;) {
    usleep(50000);
    scan("corruption seen");
  }
  return NULL;
}

void* mmap(void* addr, size_t len, int prot, int flags, int fd, off_t off) {
  void* p = (void*)syscall(SYS_mmap, addr, len, prot, flags, fd, off);
  if (enabled && p != MAP_FAILED) {
    record("mmap", (uintptr_t)p, len, __builtin_return_address(0), flags);
    if (len == MB && fd == -1) {
      unsigned i = atomic_fetch_add(&narenas, 1);
      if (i < NARENAS) atomic_store(&arenas[i], (uintptr_t)p);
    }
  }
  return p;
}
void* mmap64(void* addr, size_t len, int prot, int flags, int fd, off_t off) {
  return mmap(addr, len, prot, flags, fd, off);
}

int munmap(void* addr, size_t len) {
  if (enabled) {
    record("munmap", (uintptr_t)addr, len, __builtin_return_address(0), 0);
    unsigned n = atomic_load(&narenas);
    for (unsigned i = 0; len == MB && i < n && i < NARENAS; i++)
      if (atomic_load(&arenas[i]) == (uintptr_t)addr) atomic_store(&arenas[i], 0);
  }
  return (int)syscall(SYS_munmap, addr, len);
}

int sigaltstack(const stack_t* ss, stack_t* old) {
  if (enabled && ss)
    record("sigaltstack", (uintptr_t)ss->ss_sp, ss->ss_size, __builtin_return_address(0),
           ss->ss_flags);
  return (int)syscall(SYS_sigaltstack, ss, old);
}

typedef struct {
  void* (*fn)(void*);
  void* arg;
} Start;

static void log_thread(const char* kind, void* caller) {
  pthread_attr_t a;
  void* lo = NULL;
  size_t len = 0;
  if (!pthread_getattr_np(pthread_self(), &a)) {
    pthread_attr_getstack(&a, &lo, &len);
    pthread_attr_destroy(&a);
  }
  record(kind, (uintptr_t)lo, len, caller, 0);
}

static void* trampoline(void* p) {
  Start s = *(Start*)p;
  free(p);
  log_thread("thread-start", (void*)s.fn);
  void* r = s.fn(s.arg);
  log_thread("thread-end", (void*)s.fn);
  return r;
}

int pthread_create(pthread_t* t, const pthread_attr_t* a, void* (*fn)(void*), void* arg) {
  static int (*real)(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*);
  if (!real) real = dlsym(RTLD_NEXT, "pthread_create");
  if (!enabled) return real(t, a, fn, arg);
  Start* s = malloc(sizeof *s);
  *s = (Start){fn, arg};
  return real(t, a, trampoline, s);
}

extern void __asan_set_death_callback(void (*)(void)) __attribute__((weak));

static void on_death(void) {
  scan("found at crash");
  out("MONITOR death: dumps=%d arenas=%u events=%u\n", atomic_load(&dumps), atomic_load(&narenas),
      atomic_load(&nevents));
}

__attribute__((constructor)) static void init(void) {
  char cmd[4096] = {0};
  FILE* f = fopen("/proc/self/cmdline", "r");
  size_t n = f ? fread(cmd, 1, sizeof cmd - 1, f) : 0;
  if (f) fclose(f);
  for (size_t i = 0; i < n; i++)
    if (!cmd[i]) cmd[i] = ' ';
  const char* target = getenv("LINALG_MONITOR_TARGET");
  if (!strstr(cmd, target ? target : "test_linalg.py")) return;
  const char* dir = getenv("LINALG_MONITOR_DIR");
  if (dir) {
    char path[512];
    snprintf(path, sizeof path, "%s/monitor.%d", dir, getpid());
    outfd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (outfd < 0) outfd = 2;
  }
  enabled = 1;
  if (__asan_set_death_callback) __asan_set_death_callback(on_death);
  pthread_t t;
  int (*real)(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*) =
      dlsym(RTLD_NEXT, "pthread_create");
  pthread_attr_t detached;
  pthread_attr_init(&detached);
  pthread_attr_setdetachstate(&detached, PTHREAD_CREATE_DETACHED);
  real(&t, &detached, watch, NULL);
  out("MONITOR active pid=%d %.300s\n", getpid(), cmd);
}
