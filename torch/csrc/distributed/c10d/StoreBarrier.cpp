#include <torch/csrc/distributed/c10d/Store.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace c10d {
namespace {

using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::milliseconds;
constexpr auto kPollInterval = Milliseconds(5);
constexpr std::string_view kStatePrefix = "__c10d_reusable_barrier_v1__/";
constexpr std::string_view kEncoding = "v1:";

struct BarrierState {
  uint64_t generation = 0;
  uint64_t worldSize = 0;
  uint64_t arrivals = 0;
  std::array<uint64_t, 2> revision = {};

  std::string encode() const {
    return std::string(kEncoding) + std::to_string(generation) + ":" +
        std::to_string(worldSize) + ":" + std::to_string(arrivals) + ":" +
        std::to_string(revision[0]) + ":" + std::to_string(revision[1]);
  }

  static BarrierState decode(std::string_view encoded) {
    auto read = [&](bool last) {
      const auto sep = encoded.find(':');
      TORCH_CHECK_WITH(
          DistStoreError,
          last == (sep == std::string_view::npos),
          "Malformed reusable barrier state");
      const auto field = encoded.substr(0, sep);
      uint64_t value = 0;
      const auto [end, error] =
          std::from_chars(field.data(), field.data() + field.size(), value);
      TORCH_CHECK_WITH(
          DistStoreError,
          error == std::errc{} && end == field.data() + field.size(),
          "Malformed reusable barrier state");
      if (!last) {
        encoded.remove_prefix(sep + 1);
      }
      return value;
    };
    TORCH_CHECK_WITH(
        DistStoreError,
        encoded.starts_with(kEncoding),
        "Invalid reusable barrier state or reserved key removed");
    encoded.remove_prefix(kEncoding.size());
    BarrierState state;
    state.generation = read(false);
    state.worldSize = read(false);
    state.arrivals = read(false);
    state.revision[0] = read(false);
    state.revision[1] = read(true);
    TORCH_CHECK_WITH(
        DistStoreError,
        state.arrivals == 0 ? state.worldSize == 0
                            : state.arrivals < state.worldSize,
        "Invalid reusable barrier arrival count");
    return state;
  }
};

std::array<uint64_t, 2> makeRevision() {
  std::random_device random;
  std::uniform_int_distribution<uint64_t> uniform;
  return {uniform(random), uniform(random)};
}

class BarrierDeadline {
 public:
  explicit BarrierDeadline(Milliseconds timeout) : timeout_(timeout) {}

  bool expired() const {
    return timeout_ != Store::kNoTimeout && elapsed() >= timeout_;
  }

  void pause() const {
    const auto interval = timeout_ == Store::kNoTimeout
        ? kPollInterval
        : std::min(kPollInterval, timeout_ - elapsed());
    if (interval > Milliseconds::zero()) {
      std::this_thread::sleep_for(interval);
    }
  }

 private:
  Milliseconds elapsed() const {
    return std::chrono::duration_cast<Milliseconds>(Clock::now() - start_);
  }

  const Clock::time_point start_ = Clock::now();
  const Milliseconds timeout_;
};

std::string readState(Store& store, const std::string& stateKey) {
  // A nonempty expected value that cannot be a valid encoded state makes
  // this a read-only compareSet, including when the key has been removed.
  static const std::string probe = "read";
  return store.compareSet(stateKey, probe, probe);
}

bool withdraw(
    Store& store,
    const std::string& stateKey,
    std::string observed,
    uint64_t generation,
    const std::array<uint64_t, 2>& revision) {
  while (true) {
    auto state = BarrierState::decode(observed);
    if (state.generation != generation) {
      // Completion won the race with timeout cleanup.
      return false;
    }
    TORCH_CHECK_WITH(
        DistStoreError, state.arrivals > 0, "Missing reusable barrier arrival");
    if (--state.arrivals == 0) {
      state.worldSize = 0;
    }
    state.revision = revision;
    auto desired = state.encode();
    observed = store.compareSet(stateKey, observed, desired);
    if (observed == desired) {
      return true;
    }
  }
}

} // namespace

void Store::barrierReusable(
    const std::string& key,
    int64_t worldSize,
    const std::chrono::milliseconds& timeout) {
  TORCH_CHECK_WITH(DistStoreError, worldSize > 0, "world_size must be positive");
  TORCH_CHECK_WITH(
      DistStoreError, timeout >= Milliseconds::zero(), "timeout must be nonnegative");
  const BarrierDeadline deadline(timeout);
  const std::string stateKey = std::string(kStatePrefix) + key;
  const auto revision = makeRevision();
  auto observed = compareSet(stateKey, std::string{}, BarrierState{}.encode());
  uint64_t generation;
  while (true) {
    auto state = BarrierState::decode(observed);
    TORCH_CHECK_WITH(
        DistStoreError,
        state.worldSize == 0 || state.worldSize == static_cast<uint64_t>(worldSize),
        "Reusable barrier world_size differs from the active generation");
    TORCH_CHECK_WITH(
        DistStoreError, !deadline.expired(), "Reusable barrier wait timeout");
    generation = state.generation;
    state.worldSize = static_cast<uint64_t>(worldSize);
    const bool completes = ++state.arrivals == state.worldSize;
    if (completes) {
      TORCH_CHECK_WITH(
          DistStoreError,
          generation < std::numeric_limits<uint64_t>::max(),
          "Reusable barrier generation counter exhausted");
      ++state.generation;
      state.worldSize = 0;
      state.arrivals = 0;
    }
    // compareSet returns the current bytes, even on a failed exchange. A
    // distinct revision prevents another arrival from looking like our own.
    state.revision = revision;
    auto desired = state.encode();
    observed = compareSet(stateKey, observed, desired);
    if (observed == desired) {
      if (completes) {
        return;
      }
      break;
    }
  }

  while (true) {
    observed = readState(*this, stateKey);
    if (BarrierState::decode(observed).generation != generation) {
      return;
    }
    if (deadline.expired()) {
      auto withdrawalRevision = revision;
      withdrawalRevision[1] ^= 1;
      TORCH_CHECK_WITH(
          DistStoreError,
          !withdraw(
              *this,
              stateKey,
              std::move(observed),
              generation,
              withdrawalRevision),
          "Reusable barrier wait timeout");
      return;
    }
    deadline.pause();
  }
}

} // namespace c10d
