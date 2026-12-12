#pragma once

#include <cstddef>
#include <list>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace c10d::detail {

// Owned by the server event loop. The lists preserve registration order for
// queues, and the reverse index bounds cancellation to one connection's keys.
template <typename Client>
class TCPStoreWaitIndex {
 public:
  enum class Mode { All, Any };
  struct Completion {
    Client client;
    std::optional<size_t> index;
  };

  bool contains(const Client& client) const {
    return subscriptions_.contains(client);
  }

  void add(const Client& client, Mode mode, const std::vector<std::string>& keys) {
    auto [state, inserted] = subscriptions_.try_emplace(client, mode);
    if (!inserted) {
      return;
    }
    try {
      for (size_t i = 0; i < keys.size(); ++i) {
        auto [position, unique] = state->second.entries.try_emplace(keys[i]);
        if (!unique) {
          continue;
        }
        try {
          auto& queue = byKey_[keys[i]];
          position->second = queue.emplace(queue.end(), Entry{client, i});
        } catch (...) {
          state->second.entries.erase(position);
          auto queue = byKey_.find(keys[i]);
          if (queue != byKey_.end() && queue->second.empty()) {
            byKey_.erase(queue);
          }
          throw;
        }
      }
    } catch (...) {
      cancel(client);
      throw;
    }
    if (state->second.entries.empty()) {
      subscriptions_.erase(state);
    }
  }

  void cancel(const Client& client) {
    auto subscription = subscriptions_.extract(client);
    if (subscription.empty()) {
      return;
    }
    for (const auto& [key, entry] : subscription.mapped().entries) {
      auto queue = byKey_.find(key);
      queue->second.erase(entry);
      if (queue->second.empty()) {
        byKey_.erase(queue);
      }
    }
  }

  std::vector<Completion> notify(const std::string& key, bool one = false) {
    std::vector<Completion> ready;
    for (auto queue = byKey_.find(key); queue != byKey_.end();
         queue = byKey_.find(key)) {
      const Entry entry = queue->second.front();
      auto subscription = subscriptions_.find(entry.client);
      const bool any = subscription->second.mode == Mode::Any;
      const bool complete = any || subscription->second.entries.size() == 1;
      if (complete) {
        ready.push_back({entry.client, any ? std::optional<size_t>(entry.index)
                                          : std::nullopt});
      }
      subscription->second.entries.erase(key);
      queue->second.pop_front();
      if (queue->second.empty()) {
        byKey_.erase(queue);
      }
      if (complete) {
        cancel(entry.client);
        if (one) {
          break;
        }
      }
    }
    return ready;
  }

 private:
  struct Entry {
    Client client;
    size_t index;
  };
  using Queue = std::list<Entry>;
  struct Subscription {
    explicit Subscription(Mode mode) : mode(mode) {}
    Mode mode;
    std::unordered_map<std::string, typename Queue::iterator> entries;
  };

  std::unordered_map<std::string, Queue> byKey_;
  std::unordered_map<Client, Subscription> subscriptions_;
};

} // namespace c10d::detail
