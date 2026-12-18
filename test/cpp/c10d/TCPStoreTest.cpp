#include <c10/util/irange.h>
#include "StoreTestCommon.hpp"

#include <cstdlib>
#include <string>
#include <thread>

#include <gtest/gtest.h>

#include <torch/csrc/distributed/c10d/PrefixStore.hpp>
#include <torch/csrc/distributed/c10d/TCPStore.hpp>

#include <torch/csrc/distributed/c10d/store/TCPStoreLeaseTable.hpp>

TEST(TCPStoreLeaseTableTest, ExpiryRenewalAndFencing) {
  using namespace std::chrono_literals;
  c10d::detail::TCPStoreLeaseTable table;
  const c10d::detail::TCPStoreLeaseTable::TimePoint now{};
  const auto first = table.acquire("resource", "first", 50ms, now);
  ASSERT_GT(first, 0);
  EXPECT_EQ(table.acquire("resource", "other", 50ms, now + 1ms), 0);
  EXPECT_EQ(table.acquire("resource", "first", 500ms, now + 1ms), first);
  EXPECT_EQ(table.nextDeadline(), now + 50ms);
  ASSERT_TRUE(table.renew("resource", first, 50ms, now + 25ms));
  EXPECT_EQ(table.nextDeadline(), now + 75ms);
  EXPECT_EQ(table.acquire("resource", "other", 50ms, now + 74ms), 0);
  const auto second = table.acquire("resource", "other", 50ms, now + 75ms);
  EXPECT_GT(second, first);
  EXPECT_FALSE(table.renew("resource", first, 50ms, now + 76ms));
  EXPECT_FALSE(table.release("resource", first, now + 76ms));
  EXPECT_TRUE(table.release("resource", second, now + 76ms));
  EXPECT_FALSE(table.nextDeadline().has_value());
}

TEST(TCPStoreLeaseTableTest, PurgesExpiredLeasesInDeadlineOrder) {
  using namespace std::chrono_literals;
  c10d::detail::TCPStoreLeaseTable table;
  const c10d::detail::TCPStoreLeaseTable::TimePoint now{};
  for (int i = 0; i < 2000; ++i) {
    const auto key = std::to_string(i);
    const auto token = table.acquire(key, key, 1ms, now);
    ASSERT_TRUE(table.renew(key, token, 5ms, now));
  }
  table.expire(now + 1ms);
  EXPECT_EQ(table.nextDeadline(), now + 5ms);
  table.expire(now + 5ms);
  EXPECT_FALSE(table.nextDeadline().has_value());
}

constexpr int64_t kShortStoreTimeoutMillis = 100;
constexpr int defaultTimeout = 20;

c10::intrusive_ptr<c10d::TCPStore> _createServer(
    int numWorkers = 1,
    int timeout = defaultTimeout) {
  return c10::make_intrusive<c10d::TCPStore>(
      "127.0.0.1",
      c10d::TCPStoreOptions{
          /* port */ 0,
          /* isServer */ true,
          numWorkers,
          /* waitWorkers */ false,
          /* timeout */ std::chrono::seconds(timeout),
          /* multiTenant */ false,
          /* masterListenFd */ std::nullopt});
}

// Different ports for different tests.
void testHelper(const std::string& prefix = "") {
  constexpr auto numThreads = 16;
  constexpr auto numWorkers = numThreads + 1;

  auto serverTCPStore = _createServer(numWorkers);

  auto serverStore =
      c10::make_intrusive<c10d::PrefixStore>(prefix, serverTCPStore);
  // server store
  auto serverThread = std::thread([&serverStore, &serverTCPStore] {
    // Wait for all workers to join.
    serverTCPStore->waitForWorkers();

    // Basic set/get on the server store
    c10d::test::set(*serverStore, "key0", "value0");
    c10d::test::set(*serverStore, "key1", "value1");
    c10d::test::set(*serverStore, "key2", "value2");
    c10d::test::check(*serverStore, "key0", "value0");
    c10d::test::check(*serverStore, "key1", "value1");
    c10d::test::check(*serverStore, "key2", "value2");
    serverStore->add("counter", 1);
    auto numKeys = serverStore->getNumKeys();
    // We expect 5 keys since 3 are added above, 'counter' is added by the
    // helper thread, and the init key to coordinate workers.
    EXPECT_EQ(numKeys, 5);

    // Check compareSet, does not check return value
    c10d::test::compareSet(
        *serverStore, "key0", "wrongExpectedValue", "newValue");
    c10d::test::check(*serverStore, "key0", "value0");
    c10d::test::compareSet(*serverStore, "key0", "value0", "newValue");
    c10d::test::check(*serverStore, "key0", "newValue");

    auto delSuccess = serverStore->deleteKey("key0");
    // Ensure that the key was successfully deleted
    EXPECT_TRUE(delSuccess);
    auto delFailure = serverStore->deleteKey("badKeyName");
    // The key was not in the store so the delete operation should have failed
    // and returned false.
    EXPECT_FALSE(delFailure);
    numKeys = serverStore->getNumKeys();
    EXPECT_EQ(numKeys, 4);
    auto timeout = std::chrono::milliseconds(kShortStoreTimeoutMillis);
    serverStore->setTimeout(timeout);
    EXPECT_THROW(serverStore->get("key0"), c10::Error);
  });

  // Hammer on TCPStore
  std::vector<std::thread> threads;
  constexpr auto numIterations = 1000;
  c10d::test::Semaphore sem1, sem2;

  c10d::TCPStoreOptions opts{};
  opts.port = serverTCPStore->getPort();
  opts.numWorkers = numWorkers;

  // Each thread will have a client store to send/recv data
  std::vector<c10::intrusive_ptr<c10d::TCPStore>> clientTCPStores;
  std::vector<c10::intrusive_ptr<c10d::PrefixStore>> clientStores;
  for (const auto i : c10::irange(numThreads)) {
    clientTCPStores.push_back(
        c10::make_intrusive<c10d::TCPStore>("127.0.0.1", opts));
    clientStores.push_back(
        c10::make_intrusive<c10d::PrefixStore>(prefix, clientTCPStores[i]));
  }

  std::string expectedCounterRes =
      std::to_string(numThreads * numIterations + 1);

  for (const auto i : c10::irange(numThreads)) {
    threads.emplace_back([=, &sem1, &sem2, &clientStores, &expectedCounterRes] {
      for ([[maybe_unused]] const auto j : c10::irange(numIterations)) {
        clientStores[i]->add("counter", 1);
      }
      // Let each thread set and get key on its client store
      std::string key = "thread_" + std::to_string(i);
      for (const auto j : c10::irange(numIterations)) {
        std::string val = "thread_val_" + std::to_string(j);
        c10d::test::set(*clientStores[i], key, val);
        c10d::test::check(*clientStores[i], key, val);
      }

      sem1.post();
      sem2.wait();
      // Check the counter results
      c10d::test::check(*clientStores[i], "counter", expectedCounterRes);
      // Now check other threads' written data
      for (const auto j : c10::irange(numThreads)) {
        if (j == i) {
          continue;
        }
        std::string key = "thread_" + std::to_string(i);
        std::string val = "thread_val_" + std::to_string(numIterations - 1);
        c10d::test::check(*clientStores[i], key, val);
      }
    });
  }

  sem1.wait(numThreads);
  sem2.post(numThreads);

  for (auto& thread : threads) {
    thread.join();
  }

  serverThread.join();

  // Clear the store to test that client disconnect won't shutdown the store
  clientStores.clear();
  clientTCPStores.clear();

  // Check that the counter has the expected value
  c10d::test::check(*serverStore, "counter", expectedCounterRes);

  // Check that each threads' written data from the main thread
  for (const auto i : c10::irange(numThreads)) {
    std::string key = "thread_" + std::to_string(i);
    std::string val = "thread_val_" + std::to_string(numIterations - 1);
    c10d::test::check(*serverStore, key, val);
  }
}

TEST(TCPStoreTest, testHelper) {
  testHelper();
}

TEST(TCPStoreTest, testHelperPrefix) {
  testHelper("testPrefix");
}

TEST(TCPStoreTest, testCleanShutdown) {
  int numWorkers = 2;

  auto serverTCPStore = std::make_unique<c10d::TCPStore>(
      "127.0.0.1",
      c10d::TCPStoreOptions{
          /* port */ 0,
          /* isServer */ true,
          numWorkers,
          /* waitWorkers */ false,
          /* timeout */ std::chrono::seconds(defaultTimeout)});
  c10d::test::set(*serverTCPStore, "key", "val");

  auto clientTCPStore = c10::make_intrusive<c10d::TCPStore>(
      "127.0.0.1",
      c10d::TCPStoreOptions{
          /* port */ serverTCPStore->getPort(),
          /* isServer */ false,
          numWorkers,
          /* waitWorkers */ false,
          /* timeout */ std::chrono::seconds(defaultTimeout)});
  clientTCPStore->get("key");

  auto clientThread = std::thread([&clientTCPStore] {
    EXPECT_THROW(clientTCPStore->get("invalid_key"), c10::DistNetworkError);
  });

  // start server shutdown during a client request
  serverTCPStore = nullptr;

  clientThread.join();
}

TEST(TCPStoreTest, testLibUVPartialRead) {
  int numWorkers = 2; // thread 0 creates both server and client

  // server part
  c10d::TCPStoreOptions server_opts{
      0,
      true, // is master
      numWorkers,
      false, // don't wait otherwise client thread won't spawn
      std::chrono::seconds(defaultTimeout)};

  auto serverTCPStore =
      std::make_unique<c10d::TCPStore>("127.0.0.1", server_opts);

  // client part
  c10d::TCPStoreOptions client_opts{
      serverTCPStore->getPort(),
      false, // is master
      numWorkers,
      false, // wait workers
      std::chrono::seconds(defaultTimeout)};
  auto clientTCPStore =
      c10::make_intrusive<c10d::TCPStore>("127.0.0.1", client_opts);
  auto clientThread = std::thread([&clientTCPStore] {
    std::string keyPrefix(
        "/default_pg/0//b7dc24de75e482ba2ceb9f9ee20732c25c0166d8//cuda//");
    std::string value("v");
    std::vector<uint8_t> valueBuf(value.begin(), value.end());

    // split store->set(key, valueBuf) into two requests
    for (int i = 0; i < 10; ++i) {
      std::string key = keyPrefix + std::to_string(i);
      clientTCPStore->_splitSet(key, valueBuf);

      // check the result on server
      c10d::test::check(*clientTCPStore, key, "v");
    }
  });

  clientThread.join();
}

TEST(TCPStoreTest, testLibUVSetAndWait) {
  int numWorkers = 128; // thread 0 creates both server and client
  std::vector<std::thread> threads;

  // server part
  c10d::TCPStoreOptions server_opts{
      0,
      true, // is master
      numWorkers,
      false, // don't wait otherwise client thread won't spawn
      std::chrono::seconds(defaultTimeout)};

  auto serverTCPStore =
      std::make_unique<c10d::TCPStore>("127.0.0.1", server_opts);

  // client part
  c10d::TCPStoreOptions client_opts{
      serverTCPStore->getPort(),
      false, // is master
      numWorkers,
      false, // wait workers
      std::chrono::seconds(defaultTimeout)};

  for (const auto i : c10::irange(numWorkers)) {
    threads.emplace_back([=, &client_opts] {
      auto clientTCPStore =
          c10::make_intrusive<c10d::TCPStore>("127.0.0.1", client_opts);
      std::string key("k_" + std::to_string(i));
      std::string value("v_" + std::to_string(i));
      std::vector<uint8_t> valueBuf(value.begin(), value.end());
      clientTCPStore->set(key, valueBuf);
      std::vector<std::string> all_keys;
      for (const auto j : c10::irange(numWorkers)) {
        all_keys.push_back("k_" + std::to_string(j));
      }
      clientTCPStore->wait(all_keys);
    });
  }

  for (auto& thread : threads) {
    thread.join();
  }
}

void testMultiTenantStores() {
  c10d::TCPStoreOptions opts{};
  opts.isServer = true;
  opts.multiTenant = true;

  // Construct two server stores on the same port.
  auto store1 = c10::make_intrusive<c10d::TCPStore>("localhost", opts);
  auto store2 = c10::make_intrusive<c10d::TCPStore>("localhost", opts);

  // Assert that the two stores share the same server.
  c10d::test::set(*store1, "key0", "value0");
  c10d::test::check(*store2, "key0", "value0");

  // Dispose the second instance and assert that the server is still alive.
  store2.reset();

  c10d::test::set(*store1, "key0", "value0");
  c10d::test::check(*store1, "key0", "value0");
}

TEST(TCPStoreTest, testMultiTenantStores) {
  testMultiTenantStores();
}

void testBarrier() {
  constexpr int numWorkers = 4;
  auto serverTCPStore = _createServer(numWorkers);

  std::vector<std::thread> threads;
  c10d::TCPStoreOptions client_opts{};
  client_opts.port = serverTCPStore->getPort();
  client_opts.numWorkers = numWorkers;

  for (int i = 0; i < numWorkers; ++i) {
    threads.emplace_back([=, &client_opts] {
      auto store =
          c10::make_intrusive<c10d::TCPStore>("127.0.0.1", client_opts);
      store->barrier(
          "test_barrier", numWorkers, std::chrono::seconds(defaultTimeout));
    });
  }
  for (auto& t : threads) {
    t.join();
  }
}

TEST(TCPStoreTest, testBarrier) {
  testBarrier();
}

void testBarrierTimeout() {
  auto store = _createServer(1);
  auto timeout = std::chrono::milliseconds(100);
  EXPECT_THROW(store->barrier("timeout_key", 2, timeout), c10::DistStoreError);
}

TEST(TCPStoreTest, testBarrierTimeout) {
  testBarrierTimeout();
}
