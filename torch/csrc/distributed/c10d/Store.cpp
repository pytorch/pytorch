#include <torch/csrc/distributed/c10d/Store.hpp>

#include <algorithm>
#include <thread>

namespace c10d {

std::optional<int64_t> Store::findAnyKey(
    const std::vector<std::string>& keys) {
  for (size_t i = 0; i < keys.size(); ++i) {
    if (check({keys[i]})) {
      return static_cast<int64_t>(i);
    }
  }
  return std::nullopt;
}

int64_t Store::waitAny(const std::vector<std::string>& keys) {
  return waitAny(keys, getTimeout());
}

int64_t Store::waitAny(
    const std::vector<std::string>& keys,
    const std::chrono::milliseconds& timeout) {
  TORCH_CHECK(!keys.empty(), "wait_any requires at least one key");
  TORCH_CHECK(timeout.count() >= 0, "wait_any timeout cannot be negative");
  using Clock = std::chrono::steady_clock;
  constexpr auto interval = std::chrono::milliseconds(10);
  const auto start = Clock::now();
  while (true) {
    if (auto index = findAnyKey(keys)) {
      return *index;
    }
    auto delay = interval;
    if (timeout != kNoTimeout) {
      auto remaining = timeout - std::chrono::duration_cast<
          std::chrono::milliseconds>(Clock::now() - start);
      if (remaining.count() <= 0) {
        C10_THROW_ERROR(DistStoreError, "wait_any timeout");
      }
      delay = std::min(delay, remaining);
    }
    /* sleep override */
    std::this_thread::sleep_for(delay);
  }
}

const std::chrono::milliseconds& Store::getTimeout() const noexcept {
  return timeout_;
}

// Set timeout function
void Store::setTimeout(const std::chrono::milliseconds& timeout) {
  timeout_ = timeout;
}

void Store::set(const std::string& key, const std::string& value) {
  set(key, std::vector<uint8_t>(value.begin(), value.end()));
}

std::string Store::compareSet(
    const std::string& key,
    const std::string& currentValue,
    const std::string& newValue) {
  auto value = compareSet(
      key,
      std::vector<uint8_t>(currentValue.begin(), currentValue.end()),
      std::vector<uint8_t>(newValue.begin(), newValue.end()));
  return std::string(value.begin(), value.end());
}

std::string Store::get_to_str(const std::string& key) {
  auto value = get(key);
  return std::string(value.begin(), value.end());
}

void Store::append(const std::string& key, const std::vector<uint8_t>& value) {
  // This fallback depends on compareSet
  std::vector<uint8_t> expected = value;
  std::vector<uint8_t> current;
  // cannot use get(key) as it might block forever if the key doesn't exist
  current = compareSet(key, current, expected);
  while (current != expected) {
    expected = current;
    expected.insert(expected.end(), value.begin(), value.end());
    current = compareSet(key, current, expected);
  }
}

std::vector<std::vector<uint8_t>> Store::multiGet(
    const std::vector<std::string>& keys) {
  std::vector<std::vector<uint8_t>> result;
  result.reserve(keys.size());
  for (auto& key : keys) {
    result.emplace_back(get(key));
  }
  return result;
}

void Store::multiSet(
    const std::vector<std::string>& keys,
    const std::vector<std::vector<uint8_t>>& values) {
  for (auto i : ::c10::irange(keys.size())) {
    set(keys[i], values[i]);
  }
}

bool Store::hasExtendedApi() const {
  return false;
}

void Store::barrier(
    const std::string& key,
    int64_t world_size,
    const std::chrono::milliseconds& timeout) {
  // Default implementation using add() + wait() pattern.
  // Subclasses can override this with optimized implementations.
  std::string numMembersKey = key + "/num_members";
  std::string lastMemberKey = key + "/last_member";

  int64_t idx = add(numMembersKey, 1);
  if (idx == world_size) {
    set(lastMemberKey, std::vector<uint8_t>{'1'});
  }
  wait({lastMemberKey}, timeout);
}

} // namespace c10d
