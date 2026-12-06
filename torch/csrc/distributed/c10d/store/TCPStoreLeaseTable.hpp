#pragma once

#include <chrono>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace c10d::detail {

// This table is confined to the TCPStore event loop. All decisions use the
// server's monotonic clock, so worker clocks need not agree.
class TCPStoreLeaseTable {
 public:
  using Clock = std::chrono::steady_clock;
  using TimePoint = Clock::time_point;
  using Duration = std::chrono::milliseconds;

  uint64_t acquire(
      const std::string& key,
      const std::string& requestId,
      Duration ttl,
      TimePoint now) {
    expire(now);
    validateTtl(ttl);
    if (auto existing = leases_.find(key); existing != leases_.end()) {
      return existing->second.requestId == requestId ? existing->second.token
                                                     : 0;
    }
    if (nextToken_ == std::numeric_limits<uint64_t>::max()) {
      throw std::overflow_error("TCPStore fencing token space exhausted");
    }
    auto deadline = deadlines_.emplace(now + ttl, key);
    try {
      leases_.emplace(key, Lease{requestId, ++nextToken_, deadline});
    } catch (...) {
      deadlines_.erase(deadline);
      throw;
    }
    return nextToken_;
  }

  bool renew(
      const std::string& key, uint64_t token, Duration ttl, TimePoint now) {
    expire(now);
    validateTtl(ttl);
    auto lease = leases_.find(key);
    if (lease == leases_.end() || lease->second.token != token) {
      return false;
    }
    auto deadline = deadlines_.emplace(now + ttl, key);
    deadlines_.erase(lease->second.deadline);
    lease->second.deadline = deadline;
    return true;
  }

  bool holds(const std::string& key, uint64_t token, TimePoint now) {
    expire(now);
    const auto lease = leases_.find(key);
    return lease != leases_.end() && lease->second.token == token;
  }

  bool release(const std::string& key, uint64_t token, TimePoint now) {
    expire(now);
    auto lease = leases_.find(key);
    if (lease == leases_.end() || lease->second.token != token) {
      return false;
    }
    deadlines_.erase(lease->second.deadline);
    leases_.erase(lease);
    return true;
  }

  void expire(TimePoint now) {
    while (!deadlines_.empty() && deadlines_.begin()->first <= now) {
      auto expired = deadlines_.begin();
      leases_.erase(expired->second);
      deadlines_.erase(expired);
    }
  }

  std::optional<TimePoint> nextDeadline() const {
    if (deadlines_.empty()) {
      return std::nullopt;
    }
    return deadlines_.begin()->first;
  }

 private:
  static void validateTtl(Duration ttl) {
    if (ttl <= Duration::zero()) {
      throw std::invalid_argument("TCPStore lease TTL must be positive");
    }
  }

  using Deadlines = std::multimap<TimePoint, std::string>;
  struct Lease {
    std::string requestId;
    uint64_t token;
    Deadlines::iterator deadline;
  };

  std::unordered_map<std::string, Lease> leases_;
  Deadlines deadlines_;
  uint64_t nextToken_ = 0;
};

} // namespace c10d::detail
