#include <ATen/native/torq_tile/BuildConfig.h>
#include <ATen/native/torq_tile/Capabilities.h>
#include <c10/util/CallOnce.h>

#include <atomic>
#include <limits>

#if defined(__linux__) && defined(__riscv) &&            \
    (AT_TORQ_TILE_HAS_RVV || AT_TORQ_TILE_HAS_RVV_F16 || \
     AT_TORQ_TILE_HAS_RVV_BF16)
#include <setjmp.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>
#include <cerrno>
#include <cfenv>
#include <cstdint>
#include <cstdio>
#endif

namespace at::native::torq_tile {
namespace {

constexpr unsigned capability_bit(Capability capability) {
  return 1U << static_cast<unsigned>(capability);
}

static_assert(
    static_cast<unsigned>(Capability::Count) <
    std::numeric_limits<unsigned>::digits);
constexpr unsigned kFp16 = capability_bit(Capability::RvvFp16);
constexpr unsigned kInitialized = capability_bit(Capability::Count);
constexpr unsigned kCompiledCapabilities =
    (AT_TORQ_TILE_HAS_RVV_F16 ? kFp16 : 0);
c10::once_flag initialization;
std::atomic<unsigned> capabilities{0};

#if defined(__linux__) && defined(__riscv) &&            \
    (AT_TORQ_TILE_HAS_RVV || AT_TORQ_TILE_HAS_RVV_F16 || \
     AT_TORQ_TILE_HAS_RVV_BF16)
// Stable Linux UAPI definitions, kept private so old sysroot headers work too.
// https://docs.kernel.org/arch/riscv/hwprobe.html
struct HwprobePair {
  int64_t key;
  uint64_t value;
};

constexpr int64_t kImaExt0 = 4;
constexpr uint64_t kV = uint64_t{1} << 2;
constexpr uint64_t kZfh = uint64_t{1} << 27;
constexpr uint64_t kZvfh = uint64_t{1} << 30;

#if defined(SYS_riscv_hwprobe)
constexpr long kHwprobeSyscall = SYS_riscv_hwprobe;
#elif defined(__NR_riscv_hwprobe)
constexpr long kHwprobeSyscall = __NR_riscv_hwprobe;
#else
// RISC-V Linux reserves __NR_arch_specific_syscall + 14 for hwprobe.
constexpr long kHwprobeSyscall = 244 + 14;
#endif

extern "C" {
int torq_tile_probe_rvv();
extern const char torq_tile_probe_rvv_begin[];
extern const char torq_tile_probe_rvv_end[];
}

// Keep the entire probe, including its return, within explicit PC boundaries.
// A top-level assembly leaf also prevents compiler-generated ISA instructions
// from escaping those boundaries. Only caller-saved registers are modified.
asm(R"(
  .pushsection .text,"ax",@progbits
  .option push
  .option arch, rv64gcv
  .balign 4
  .globl torq_tile_probe_rvv
  .hidden torq_tile_probe_rvv
  .type torq_tile_probe_rvv, @function
  .globl torq_tile_probe_rvv_begin
  .hidden torq_tile_probe_rvv_begin
  .globl torq_tile_probe_rvv_end
  .hidden torq_tile_probe_rvv_end
torq_tile_probe_rvv:
torq_tile_probe_rvv_begin:
  csrr t1, vlenb
  li t0, 16
  bltu t1, t0, 1f
  li t0, 1
  vsetvli t1, t0, e64, m1, ta, ma
  bne t1, t0, 1f
  li t0, 1
  vsetvli t1, t0, e32, m1, ta, ma
  bne t1, t0, 1f
  vmv.v.i v0, 1
  vadd.vv v0, v0, v0
  vmv.x.s t1, v0
  li t0, 2
  bne t1, t0, 1f
  li t0, 0x3f800000
  fmv.w.x ft0, t0
  vfmv.v.f v0, ft0
  vfmacc.vf v0, ft0, v0
  vfmv.f.s ft1, v0
  fmv.x.w t1, ft1
  li t0, 0x40000000
  bne t1, t0, 1f
  li a0, 1
  ret
1:
  li a0, 0
  ret
torq_tile_probe_rvv_end:
  .size torq_tile_probe_rvv, .-torq_tile_probe_rvv
  .option pop
  .popsection
)");

extern "C" {
int torq_tile_probe_fp16();
extern const char torq_tile_probe_fp16_begin[];
extern const char torq_tile_probe_fp16_end[];
}

// Probe Zfh arithmetic, Zvfh widening arithmetic and both vector conversions.
// All operations use exact finite values: half(1) * half(1) + float(1) = 2.
asm(R"(
  .pushsection .text,"ax",@progbits
  .option push
  .option arch, rv64gcv_zfh_zvfh
  .balign 4
  .globl torq_tile_probe_fp16
  .hidden torq_tile_probe_fp16
  .type torq_tile_probe_fp16, @function
  .globl torq_tile_probe_fp16_begin
  .hidden torq_tile_probe_fp16_begin
  .globl torq_tile_probe_fp16_end
  .hidden torq_tile_probe_fp16_end
torq_tile_probe_fp16:
torq_tile_probe_fp16_begin:
  li t0, 0x3c00
  fmv.h.x ft0, t0
  fadd.h ft1, ft0, ft0
  fmv.x.h t1, ft1
  li t0, 0x4000
  bne t1, t0, 1f
  li t0, 1
  vsetvli t1, t0, e16, m1, ta, ma
  bne t1, t0, 1f
  vfmv.v.f v0, ft0
  vfwcvt.f.f.v v2, v0
  vfwmacc.vf v2, ft0, v0
  vfncvt.f.f.w v1, v2
  vmv.x.s t1, v1
  li t0, 0x4000
  bne t1, t0, 1f
  li a0, 1
  ret
1:
  li a0, 0
  ret
torq_tile_probe_fp16_end:
  .size torq_tile_probe_fp16, .-torq_tile_probe_fp16
  .option pop
  .popsection
)");
struct HwprobeResult {
  uint64_t extensions = 0;
  bool allow_fallback = false;

  bool has_all(uint64_t required) const {
    return (extensions & required) == required;
  }
};

HwprobeResult query_hwprobe() {
  HwprobePair pair{kImaExt0, 0};
  const int saved_errno = errno;
  const long result =
      syscall(kHwprobeSyscall, &pair, size_t{1}, size_t{0}, nullptr, 0U);
  const int error = errno;
  errno = saved_errno;
  if (result == 0) {
    if (pair.key == kImaExt0) {
      // A zero bit can also mean that an older kernel does not know the bit.
      return {pair.value, true};
    }
    return {0, pair.key == -1};
  }
  if (error == ENOSYS || error == EPERM || error == EACCES) {
    return {0, true};
  }
  // EFAULT/EINVAL indicate an invalid request, not an absent extension.
  std::fprintf(
      stderr,
      "torq-tile: riscv_hwprobe failed (errno %d); ISA disabled\n",
      error);
  return {};
}

// Initialization is serialized by call_once. The accepted deployment contract
// has stable ISA/VLEN and no concurrent changes to the process SIGILL action.
// Do not extend this recovery scope to real kernels or code owning C++ objects.
sigjmp_buf probe_return;
volatile sig_atomic_t probe_active = 0;
volatile uintptr_t probe_begin = 0;
volatile uintptr_t probe_end = 0;
struct sigaction previous_action{};
volatile sig_atomic_t previous_action_reset = 0;

void forward_sigill(int signum, siginfo_t* info, void* context) {
  const auto old_handler =
      previous_action_reset ? SIG_DFL : previous_action.sa_handler;
  if (old_handler == SIG_IGN && (!info || info->si_code <= 0)) {
    return;
  }
  if (old_handler == SIG_DFL || old_handler == SIG_IGN) {
    // Ignoring a synchronous hardware SIGILL is undefined. Preserve a fatal
    // outcome instead of swallowing an unrelated fault or retrying it forever.
    struct sigaction action{};
    action.sa_handler = SIG_DFL;
    sigemptyset(&action.sa_mask);
    if (sigaction(signum, &action, nullptr) != 0 || raise(signum) != 0) {
      _exit(128 + signum);
    }
    return;
  }
  if (previous_action.sa_flags & SA_RESETHAND) {
    // Track the reset for later forwarding and cleanup; do not resurrect a
    // one-shot handler after the temporary probe action is removed.
    previous_action_reset = 1;
  }
  if (previous_action.sa_flags & SA_SIGINFO) {
    previous_action.sa_sigaction(signum, info, context);
  } else {
    old_handler(signum);
  }
}

void probe_sigill(int signum, siginfo_t* info, void* context) {
  if (probe_active && info && info->si_code > 0 && context) {
    // Linux RISC-V places the interrupted PC in general register slot zero.
    const auto* uc = static_cast<const ucontext_t*>(context);
    const uintptr_t pc = uc->uc_mcontext.__gregs[0];
    if (pc >= probe_begin && pc < probe_end) {
      siglongjmp(probe_return, 1);
    }
  }
  forward_sigill(signum, info, context);
}

bool run_probe(int (*probe)(), const char* begin, const char* end) {
  const int saved_errno = errno;
  fenv_t saved_fenv;
  sigset_t saved_mask;
  if (fegetenv(&saved_fenv) != 0 ||
      sigprocmask(SIG_SETMASK, nullptr, &saved_mask) != 0 ||
      // Unblocking SIGILL could deliver an unrelated signal already pending
      // for this thread. Preserve its mask and leave this capability disabled.
      sigismember(&saved_mask, SIGILL) != 0 ||
      sigaction(SIGILL, nullptr, &previous_action) != 0) {
    errno = saved_errno;
    return false;
  }

  struct sigaction action{};
  action.sa_sigaction = probe_sigill;
  action.sa_mask = previous_action.sa_mask;
  action.sa_flags = SA_SIGINFO |
      (previous_action.sa_flags & (SA_ONSTACK | SA_NODEFER | SA_RESTART));
  if (previous_action.sa_flags & SA_RESETHAND) {
    action.sa_flags |= SA_NODEFER;
  }
  previous_action_reset = 0;
  if (sigaction(SIGILL, &action, nullptr) != 0) {
    errno = saved_errno;
    return false;
  }

  sigset_t probe_mask = saved_mask;
  sigdelset(&probe_mask, SIGILL);
  probe_begin = reinterpret_cast<uintptr_t>(begin);
  probe_end = reinterpret_cast<uintptr_t>(end);
  volatile sig_atomic_t succeeded = 0;
  // No nontrivial automatic objects may be introduced across this boundary.
  if (sigsetjmp(probe_return, 1) == 0 &&
      sigprocmask(SIG_SETMASK, &probe_mask, nullptr) == 0) {
    probe_active = 1;
    succeeded = probe() == 1;
  }
  probe_active = 0;
  probe_begin = 0;
  probe_end = 0;

  struct sigaction restore_action = previous_action;
  if (previous_action_reset) {
    restore_action = {};
    restore_action.sa_handler = SIG_DFL;
    sigemptyset(&restore_action.sa_mask);
  }
  const bool action_restored = sigaction(SIGILL, &restore_action, nullptr) == 0;
  const bool mask_restored =
      sigprocmask(SIG_SETMASK, &saved_mask, nullptr) == 0;
  const bool fenv_restored = fesetenv(&saved_fenv) == 0;
  errno = saved_errno;
  return succeeded && action_restored && mask_restored && fenv_restored;
}
#endif

unsigned detect_capabilities() {
#if defined(__linux__) && defined(__riscv) &&            \
    (AT_TORQ_TILE_HAS_RVV || AT_TORQ_TILE_HAS_RVV_F16 || \
     AT_TORQ_TILE_HAS_RVV_BF16)
  // Hardware support does not override the kernel's per-thread vector policy.
  // Keep the UAPI values local for sysroots predating this prctl operation.
  constexpr int kRiscvVGetControl = 70;
  constexpr int kVStateCurrentMask = 3;
  constexpr int kVStateOff = 1;
  const int saved_errno = errno;
  const int vector_control = prctl(kRiscvVGetControl, 0UL, 0UL, 0UL, 0UL);
  const int control_error = errno;
  errno = saved_errno;
  if ((vector_control >= 0 &&
       (vector_control & kVStateCurrentMask) == kVStateOff) ||
      (vector_control < 0 && control_error != EINVAL &&
       control_error != ENOSYS)) {
    return 0;
  }
  const auto hw = query_hwprobe();
  const bool has_rvv = hw.has_all(kV) ||
      (hw.allow_fallback &&
       run_probe(
           torq_tile_probe_rvv,
           torq_tile_probe_rvv_begin,
           torq_tile_probe_rvv_end));
  if (!has_rvv) {
    return 0;
  }
  unsigned result = 0;
  constexpr auto fp16_required = kV | kZfh | kZvfh;
  const bool has_fp16 = hw.has_all(fp16_required) ||
      (hw.allow_fallback &&
       run_probe(
           torq_tile_probe_fp16,
           torq_tile_probe_fp16_begin,
           torq_tile_probe_fp16_end));
  if (has_fp16) {
    result |= kFp16;
  }
  return result;
#else
  return 0;
#endif
}

} // namespace

void initialize_capabilities() {
  c10::call_once(initialization, [] {
    const unsigned detected = detect_capabilities();
    const unsigned available = detected & kCompiledCapabilities;
    capabilities.store(available | kInitialized, std::memory_order_release);
  });
}

bool is_available(Capability capability) noexcept {
  if (static_cast<size_t>(capability) >=
      static_cast<size_t>(Capability::Count)) {
    return false;
  }
  return (capabilities.load(std::memory_order_acquire) & kCompiledCapabilities &
          capability_bit(capability)) != 0;
}

} // namespace at::native::torq_tile
