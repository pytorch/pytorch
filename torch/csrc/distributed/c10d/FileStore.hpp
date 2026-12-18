#pragma once

#include <sys/types.h>

#include <deque>
#include <mutex>
#include <optional>
#include <unordered_map>

#include <torch/csrc/distributed/c10d/Store.hpp>

namespace c10d {

class TORCH_API FileStore : public Store {
 public:
  explicit FileStore(std::string path, int numWorkers);

  c10::intrusive_ptr<Store> clone() override;

  ~FileStore() override;

  void set(const std::string& key, const std::vector<uint8_t>& value) override;

  std::vector<uint8_t> compareSet(
      const std::string& key,
      const std::vector<uint8_t>& expectedValue,
      const std::vector<uint8_t>& desiredValue) override;

  std::vector<uint8_t> get(const std::string& key) override;

  int64_t add(const std::string& key, int64_t value) override;

  int64_t getNumKeys() override;

  bool deleteKey(const std::string& key) override;

  bool check(const std::vector<std::string>& keys) override;

  void wait(const std::vector<std::string>& keys) override;

  void wait(
      const std::vector<std::string>& keys,
      const std::chrono::milliseconds& timeout) override;

  // Returns the path used by the FileStore.
  const std::string& getPath() const noexcept {
    return path_;
  }

  std::vector<std::string> listKeys() override;
  void queuePush(const std::string& key, const std::vector<uint8_t>& value)
      override;
  std::vector<uint8_t> queuePop(const std::string& key, bool block) override;
  int64_t queueLen(const std::string& key) override;

 protected:
  int64_t addHelper(const std::string& key, int64_t i);

  std::string path_;
  off_t pos_{0};

  int numWorkers_;
  const std::string cleanupKey_;
  const std::string refCountKey_;
  const std::string regularPrefix_;
  const std::string deletePrefix_;

  std::unordered_map<std::string, std::vector<uint8_t>> cache_;

  std::mutex activeFileOpLock_;

 private:
  std::optional<std::vector<uint8_t>> tryQueuePop(const std::string& key);
  std::unordered_map<std::string, std::deque<std::vector<uint8_t>>> queues_;
};

} // namespace c10d
