// Preloaded behind the ASAN runtime. test_linalg calls mon_check after each
// triangular solve with the solve's packed result. If those 32 bytes show up
// TARGET bytes into a 2 MB window, the page is made inaccessible during later
// solves (mon_arm, mon_disarm) so that the writing instruction faults.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <ucontext.h>
#include <unistd.h>

#define WINDOW (2UL << 20)
#define TARGET 0x1ff610UL
#define PAGE 4096UL

static int outfd = 2;
static uintptr_t target;
static volatile int armed;
static int matches, writes, others;
static struct sigaction old_segv, old_trap;

static void out(const char* fmt, ...) {
  char buf[1024];
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  if (n > (int)sizeof buf - 1) n = sizeof buf - 1;
  if (write(outfd, buf, n) < 0) return;
}

static int safe_read(uintptr_t addr, void* dst, size_t len) {
  struct iovec l = {dst, len}, r = {(void*)addr, len};
  return process_vm_readv(getpid(), &l, 1, &r, 1, 0) == (ssize_t)len;
}

static int where(uintptr_t pc, char* buf, size_t n) {
  Dl_info d;
  if (pc < PAGE || !dladdr((void*)pc, &d) || !d.dli_fname) {
    snprintf(buf, n, "?");
    return 0;
  }
  const char* base = strrchr(d.dli_fname, '/');
  snprintf(buf, n, "%s+0x%lx %s", base ? base + 1 : d.dli_fname, pc - (uintptr_t)d.dli_fbase,
           d.dli_sname ? d.dli_sname : "");
  return 1;
}

static void protect(int prot) { mprotect((void*)(target & ~(PAGE - 1)), PAGE, prot); }

static void on_segv(int sig, siginfo_t* si, void* ctx) {
  uintptr_t addr = (uintptr_t)si->si_addr, page = target & ~(PAGE - 1);
  greg_t* r = ((ucontext_t*)ctx)->uc_mcontext.gregs;
  // Vector stores can report any address of the access.
  if (!target || addr < page || addr >= page + PAGE) {
    sigaction(sig, &old_segv, NULL);
    return;
  }
  int hit = addr + 64 > target && addr < target + 32 && (r[REG_ERR] & 2);
  if (hit ? writes++ < 12 : others++ < 12) {
    char name[256];
    unsigned char code[16] = {0};
    where(r[REG_RIP], name, sizeof name);
    safe_read(r[REG_RIP], code, sizeof code);
    out("MONITOR %s %s addr=0x%lx tid=%d pc=0x%llx %s code=", hit ? "WRITER" : "other",
        r[REG_ERR] & 2 ? "write" : "read", addr, gettid(), r[REG_RIP], name);
    for (int i = 0; i < 16; i++) out("%02x", code[i]);
    out("\n");
    if (hit) {
      static const char* names[] = {"r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15", "rdi",
                                    "rsi", "rbp", "rbx", "rdx", "rax", "rcx", "rsp", "rip"};
      for (int i = 0; i < 17; i++) out("%s=0x%llx ", names[i], r[i]);
      out("\n");
      uintptr_t word, sp = r[REG_RSP];
      for (int i = 0, n = 0; i < 2048 && n < 24; i++)
        if (safe_read(sp + i * 8, &word, 8) && where(word, name, sizeof name)) {
          out("MONITOR   stack+0x%x 0x%lx %s\n", i * 8, word, name);
          n++;
        }
    }
  }
  protect(PROT_READ | PROT_WRITE);
  r[REG_EFL] |= 0x100;
}

static void on_trap(int sig, siginfo_t* si, void* ctx) {
  (void)sig, (void)si;
  ((ucontext_t*)ctx)->uc_mcontext.gregs[REG_EFL] &= ~0x100LL;
  if (armed) protect(PROT_NONE);
}

void mon_arm(void) {
  if (!target) return;
  int (*real)(int, const struct sigaction*, struct sigaction*) = dlsym(RTLD_NEXT, "sigaction");
  struct sigaction sa = {.sa_flags = SA_SIGINFO | SA_NODEFER};
  sa.sa_sigaction = on_segv;
  real(SIGSEGV, &sa, &old_segv);
  sa.sa_sigaction = on_trap;
  real(SIGTRAP, &sa, &old_trap);
  armed = 1;
  protect(PROT_NONE);
}

void mon_disarm(void) {
  if (!armed) return;
  armed = 0;
  protect(PROT_READ | PROT_WRITE);
  int (*real)(int, const struct sigaction*, struct sigaction*) = dlsym(RTLD_NEXT, "sigaction");
  real(SIGSEGV, &old_segv, NULL);
  real(SIGTRAP, &old_trap, NULL);
}

static int matches_want(const float* f, const float* want) {
  for (int i = 0; i < 8; i++)
    if (!(fabsf(f[i] - want[i]) <= 1e-4f * fabsf(want[i]))) return 0;
  return 1;
}

static void dump_maps(uintptr_t around) {
  FILE* maps = fopen("/proc/self/maps", "r");
  char line[512];
  uintptr_t lo, hi;
  while (maps && fgets(line, sizeof line, maps))
    if (sscanf(line, "%lx-%lx", &lo, &hi) == 2 && lo < around + 64 * WINDOW &&
        hi + 64 * WINDOW > around)
      out("MONITOR map %s", line);
  if (maps) fclose(maps);
}

// With full set, searches all writable memory instead of the target offset.
void mon_check(const char* tag, const float* want, int full) {
  static float buf[(1 << 20) / 4 + 8];
  FILE* maps = fopen("/proc/self/maps", "r");
  char line[512], perm[8];
  uintptr_t lo, hi, found = 0;
  while (maps && fgets(line, sizeof line, maps)) {
    if (sscanf(line, "%lx-%lx %7s", &lo, &hi, perm) != 3 || strncmp(perm, "rw", 2) ||
        hi - lo > (1UL << 30))
      continue;
    if (!full) {
      for (uintptr_t a = (lo & ~(WINDOW - 1)) + TARGET; a + 32 <= hi; a += WINDOW)
        if (a >= lo && safe_read(a, buf, 32) && matches_want(buf, want)) {
          if (matches++ < 40) out("MONITOR MATCH after %s at 0x%lx in %s", tag, a, line);
          if (hi - lo != 32UL << 20) found = a;
        }
      continue;
    }
    for (uintptr_t a = lo; a < hi; a += 1 << 20) {
      size_t len = hi - a < sizeof buf ? hi - a : sizeof buf;
      if (!safe_read(a, buf, len)) continue;
      for (size_t i = 0; i + 8 <= len / 4; i += 4)
        if (matches_want(buf + i, want) && a + i * 4 != (uintptr_t)want)
          out("MONITOR COPY after %s at 0x%lx mod2M=0x%lx in %s", tag, a + i * 4,
              (a + i * 4) % WINDOW, line);
    }
  }
  if (maps) fclose(maps);
  if (found && !target) {
    out("MONITOR TARGET 0x%lx first seen after %s\n", found, tag);
    dump_maps(found);
    target = found;
  }
}

__attribute__((constructor)) static void init(void) {
  const char* dir = getenv("LINALG_MONITOR_DIR");
  if (!dir) return;
  char path[512];
  snprintf(path, sizeof path, "%s/monitor.%d", dir, getpid());
  int fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
  if (fd >= 0) outfd = fd;
}
