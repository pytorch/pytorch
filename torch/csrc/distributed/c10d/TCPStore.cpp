#include <c10/util/WaitCounter.h>
#include <c10/util/irange.h>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <torch/csrc/distributed/c10d/Backoff.hpp>
#include <torch/csrc/distributed/c10d/TCPStore.hpp>
#include <torch/csrc/distributed/c10d/Utils.hpp>
#include <torch/csrc/distributed/c10d/logging.h>
#include <torch/csrc/distributed/c10d/store/TCPStoreBackend.hpp>
#include <torch/csrc/distributed/c10d/store/TCPStoreTLS.hpp>

#include <chrono>
#include <limits>
#include <fstream>
#include <optional>
#include <thread>
#include <unordered_map>
#include <utility>

namespace c10d {
namespace detail {

// Manages the lifecycle of a server daemon.
class TCPServer {
 public:
  static std::shared_ptr<TCPServer> start(const TCPStoreOptions& opts);

  std::uint16_t port() const noexcept {
    return port_;
  }

  explicit TCPServer(
      std::uint16_t port,
      std::unique_ptr<BackgroundThread>&& daemon,
      TLSConfig tls = {})
      : port_{port}, daemon_{std::move(daemon)}, tls_{std::move(tls)} {}

  std::string repr() const {
    return fmt::format("TCPServer(port={})", port_);
  }

 private:
  std::uint16_t port_;
  std::unique_ptr<BackgroundThread> daemon_;
  TLSConfig tls_;

  // We store weak references to all TCPServers for which the caller requested
  // multi-tenancy.
  static std::unordered_map<std::uint16_t, std::weak_ptr<TCPServer>>
      cachedServers_;

  static std::mutex cache_mutex_;
};

std::unordered_map<std::uint16_t, std::weak_ptr<TCPServer>>
    TCPServer::cachedServers_{};

std::mutex TCPServer::cache_mutex_{};

std::shared_ptr<TCPServer> TCPServer::start(const TCPStoreOptions& opts) {
  auto tls = tlsConfig(opts);
  auto startCore = [&opts, &tls]() {
    auto daemon = create_libuv_tcpstore_backend(opts);
    daemon->start();
    return std::make_shared<TCPServer>(daemon->port(), std::move(daemon), tls);
  };

  std::shared_ptr<TCPServer> server{};

  if (opts.multiTenant) {
    std::lock_guard<std::mutex> guard{cache_mutex_};

    // If the caller is okay with a multi-tenant store, first check if we
    // already have a TCPServer running on the specified port.
    if (opts.port > 0) {
      auto pos = cachedServers_.find(opts.port);
      if (pos != cachedServers_.end()) {
        server = pos->second.lock();
        if (server != nullptr) {
          TORCH_CHECK_WITH(
              DistStoreError,
              server->tls_.sameSettings(tls),
              "multi_tenant TCPStore server on port ",
              opts.port,
              " was started with a different TLS configuration");
          return server;
        }

        // Looks like the TCPStore has been disposed, make sure that we release
        // the control block.
        cachedServers_.erase(pos);
      }
    }

    server = startCore();

    cachedServers_.emplace(server->port(), server);
  } else {
    server = startCore();
  }

  return server;
}

class TCPClient {
 public:
  static std::unique_ptr<TCPClient> connect(
      const SocketAddress& addr,
      const TCPStoreOptions& opts,
      std::shared_ptr<Backoff> backoff,
      const std::shared_ptr<TLSContext>& tlsContext);

  void sendRaw(uint8_t* data, size_t length) {
    try {
      tcputil::sendBytes(io(), data, length);
    } catch (const std::exception& e) {
      C10D_WARNING("sendBytes failed on {}: {}", socket_.repr(), e.what());
      throw;
    }
  }

  std::vector<std::uint8_t> receiveBits() {
    try {
      return tcputil::recvVector<std::uint8_t>(io());
    } catch (const std::exception& e) {
      C10D_WARNING("recvVector failed on {}: {}", socket_.repr(), e.what());
      throw;
    }
  }

  template <typename T>
  T receiveValue() {
    try {
      return tcputil::recvValue<T>(io());
    } catch (const std::exception& e) {
      C10D_WARNING("recvValue failed on {}: {}", socket_.repr(), e.what());
      throw;
    }
  }
  template <typename T>
  std::optional<T> receiveValueWithTimeout(std::chrono::milliseconds timeout) {
    // Negative timeout waits forever, as in Socket::waitForInput.
    bool ready = tls_
        ? tls_->waitForInput(
              socket_.handle(),
              timeout.count() < 0 ? std::chrono::steady_clock::time_point::max()
                                  : std::chrono::steady_clock::now() + timeout)
        : socket_.waitForInput(timeout);
    if (!ready) {
      return {};
    }

    try {
      return tcputil::recvValue<T>(io());
    } catch (const std::exception& e) {
      C10D_WARNING(
          "recvValueWithTimeout failed on {}: {}", socket_.repr(), e.what());
      throw;
    }
  }
  void setTimeout(std::chrono::milliseconds value);

  explicit TCPClient(Socket&& socket, std::unique_ptr<TLSSession> tls = nullptr)
      : socket_{std::move(socket)}, tls_{std::move(tls)} {}

  std::string repr() const {
    return fmt::format("TCPClient({})", socket_.repr());
  }

 private:
  SocketIO io() const {
    return SocketIO{socket_.handle(), tls_.get()};
  }

  Socket socket_;
  std::unique_ptr<TLSSession> tls_;
};

std::unique_ptr<TCPClient> TCPClient::connect(
    const SocketAddress& addr,
    const TCPStoreOptions& opts,
    std::shared_ptr<Backoff> backoff,
    const std::shared_ptr<TLSContext>& tlsContext) {
  // The TLS handshake gets the time left after connecting.
  std::optional<TLSSession::Deadline> deadline;
  if (opts.timeout != std::chrono::milliseconds::zero()) {
    deadline = std::chrono::steady_clock::now() + opts.timeout;
  }
  Socket socket = Socket::connect(
      addr.host,
      addr.port,
      SocketOptions{}
          .connect_timeout(opts.timeout)
          .connect_backoff(std::move(backoff)));

  if (!tlsContext) {
    return std::make_unique<TCPClient>(std::move(socket));
  }
  auto tls = std::make_unique<TLSSession>(tlsContext);
  tls->handshake(socket.handle(), deadline);
  return std::make_unique<TCPClient>(std::move(socket), std::move(tls));
}

void TCPClient::setTimeout(std::chrono::milliseconds value) {
  if (value == std::chrono::milliseconds::zero()) {
    return;
  }

#ifdef _WIN32
  struct timeval timeoutTV = {
      static_cast<long>(value.count() / 1000),
      static_cast<long>((value.count() % 1000) * 1000)};
#else
  struct timeval timeoutTV = {
      .tv_sec = value.count() / 1000,
      .tv_usec = static_cast<suseconds_t>((value.count() % 1000) * 1000),
  };
#endif
  SYSCHECK_ERR_RETURN_NEG1(::setsockopt(
      socket_.handle(),
      SOL_SOCKET,
      SO_RCVTIMEO,
      reinterpret_cast<char*>(&timeoutTV),
      sizeof(timeoutTV)));
}

class SendBuffer {
  // ethernet mtu 1500 - 40 (ip v6 header) - 20 (tcp header)
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
  const size_t FLUSH_WATERMARK = 1440;
  std::vector<uint8_t> buffer;
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
  detail::TCPClient& client;

  void maybeFlush() {
    if (buffer.size() >= FLUSH_WATERMARK) {
      flush();
    }
  }

 public:
  SendBuffer(detail::TCPClient& client, detail::QueryType cmd)
      : client(client) {
    buffer.reserve(32); // enough for most commands
    buffer.push_back(static_cast<uint8_t>(cmd));
  }

  void appendString(const std::string& str) {
    appendValue<uint64_t>(str.size());
    buffer.insert(buffer.end(), str.begin(), str.end());
    maybeFlush();
  }

  void appendBytes(const std::vector<uint8_t>& vec) {
    appendValue<uint64_t>(vec.size());
    buffer.insert(buffer.end(), vec.begin(), vec.end());
    maybeFlush();
  }

  template <typename T>
  void appendValue(T value) {
    uint8_t* begin = reinterpret_cast<uint8_t*>(&value);
    buffer.insert(buffer.end(), begin, begin + sizeof(T));
    maybeFlush();
  }

  void flush() {
    if (!buffer.empty()) {
      client.sendRaw(buffer.data(), buffer.size());
      buffer.clear();
    }
  }
};

} // namespace detail

using detail::Socket;

// TCPStore class methods

// Although we still allow multi-params in ctor in Python, that behavior is
// removed from cpp and we construct the opts implicitly for users in the pybind
// of TCPStore.
TCPStore::TCPStore(std::string host, const TCPStoreOptions& opts)
    : Store{opts.timeout},
      addr_{std::move(host)},
      numWorkers_{opts.numWorkers} {
  STATIC_SCOPED_WAIT_COUNTER(pytorch.wait_counter.TCPStore__init);

  if (!opts.useLibUV) {
    TORCH_WARN_ONCE(
        "TCPStoreOptions::useLibUV=false is deprecated and ignored since PyTorch 2.16: "
        "libuv is the only backend. Remove the option to silence this warning.");
  }
  // Resolved once for the server and connect retries. clone() reuses the
  // resolved certificate paths or PSK value but builds a new context.
  auto tls = detail::tlsConfig(opts);
  C10D_INFO(
      "TCPStore selected transport: {}",
      !tls.enabled() ? "plaintext"
                     : (tls.psk.empty() ? "certificate TLS" : "PSK TLS"));
  // Checks the platform, OpenSSL and files before the backend.
  auto clientTls = detail::TLSContext::fromConfig(tls, /*isServer=*/false);
  if (opts.isServer) {
    TORCH_CHECK_WITH(
        DistStoreError,
        ::c10d::detail::is_libuv_tcpstore_backend_available(),
        "TCPStore server requires libuv but PyTorch was built without libuv support.");
  }
  auto optional = [](const std::string& value) -> std::optional<std::string> {
    return value.empty() ? std::nullopt : std::make_optional(value);
  };
  tls_ = {
      optional(tls.cert),
      optional(tls.key),
      optional(tls.ca),
      optional(tls.psk),
      optional(tls.peerCert.oid),
      optional(tls.peerCert.value),
      optional(tls.peerCert.prefix)};
  if (!tls.enabled()) {
    // Preserve disabled TLS even if the environment changes.
    tls_.cert = "";
  }

  Socket::initialize();

  addr_.port = opts.port;

  if (opts.isServer) {
    try {
      TCPStoreOptions serverOpts = opts;
      tls_.applyTo(serverOpts);
      server_ = detail::TCPServer::start(serverOpts);
      // server successfully started
      C10D_DEBUG("The server has started on port = {}.", server_->port());
      addr_.port = server_->port();
    } catch (const SocketError&) {
      bool useAgentStore = getCvarBool({"TORCHELASTIC_USE_AGENT_STORE"}, false);
      int masterPort = getCvarInt({"MASTER_PORT"}, 0);
      if (useAgentStore && masterPort == opts.port) {
        C10D_ERROR(
            "The server socket on {} has failed to bind. "
            "TORCHELASTIC_USE_AGENT_STORE is enabled so ignoring the error.",
            opts.port);
      } else {
        throw;
      }
    }

    std::ifstream maxconnFile("/proc/sys/net/core/somaxconn");
    if (maxconnFile.good() && numWorkers_.has_value()) {
      try {
        std::string str(
            (std::istreambuf_iterator<char>(maxconnFile)),
            std::istreambuf_iterator<char>());
        std::size_t somaxconn = std::stoll(str);
        if (somaxconn < *numWorkers_) {
          C10D_WARNING(
              "Starting store with {} workers but somaxconn is {}."
              "This might cause instability during bootstrap, consider increasing it.",
              *numWorkers_,
              somaxconn);
        }
      } catch (std::logic_error& e) {
        C10D_INFO("failed to parse somaxconn proc file due to {}", e.what());
      }
    }
  }

  // Try connecting several times -- if the server listen backlog is full it may
  // fail on the first send in validate.
  auto deadline = std::chrono::steady_clock::now() + opts.timeout;
  auto backoff = std::make_shared<ExponentialBackoffWithJitter>();

  auto retry = 0;
  do {
    try {
      client_ = detail::TCPClient::connect(addr_, opts, backoff, clientTls);
      // TCP connection established
      C10D_DEBUG("TCP client connected to host {}:{}", addr_.host, addr_.port);

      // client's first query for validation
      validate();

      // ping to verify network connectivity
      ping();

      // success
      break;
    } catch (const c10::DistNetworkError& ex) {
      if (deadline < std::chrono::steady_clock::now()) {
        C10D_ERROR(
            "TCP client failed to connect/validate to host {}:{} - timed out (try={}, timeout={}ms): {}",
            addr_.host,
            addr_.port,
            retry,
            opts.timeout.count(),
            ex.what());
        throw;
      }

      auto delayDuration = backoff->nextBackoff();

      C10D_WARNING(
          "TCP client failed to connect/validate to host {}:{} - retrying (try={}, timeout={}ms, delay={}ms): {}",
          addr_.host,
          addr_.port,
          retry,
          opts.timeout.count(),
          delayDuration.count(),
          ex.what());

      std::this_thread::sleep_for(delayDuration);
      retry += 1;
    }
  } while (true);

  if (opts.waitWorkers) {
    waitForWorkers();
  }
}

TCPStore::~TCPStore() = default;

void TCPStore::ResolvedTLSOptions::applyTo(TCPStoreOptions& opts) const {
  opts.tlsCert = cert;
  opts.tlsKey = key;
  opts.tlsCa = ca;
  opts.tlsPsk = psk;
  opts.tlsPskFile.reset();
  opts.tlsPeerCertOid = peerCertOid;
  opts.tlsPeerCertValue = peerCertValue;
  opts.tlsPeerCertPrefix = peerCertPrefix;
}

c10::intrusive_ptr<Store> TCPStore::clone() {
  TCPStoreOptions opts;
  opts.port = addr_.port;
  opts.isServer = false;
  opts.waitWorkers = false;
  opts.timeout = timeout_;
  tls_.applyTo(opts);

  return c10::make_intrusive<TCPStore>(addr_.host, opts);
}

void TCPStore::waitForWorkers() {
  STATIC_SCOPED_WAIT_COUNTER(pytorch.wait_counter.TCPStore__waitForWorkers);
  if (!numWorkers_.has_value()) {
    return;
  }

  incrementValueBy(initKey_, 1);

  // Let server block until all workers have completed, this ensures that
  // the server daemon thread is always running until the very end
  if (server_) {
    const auto start = std::chrono::steady_clock::now();
    while (true) {
      // TODO: Any chance to make this cleaner?
      std::vector<uint8_t> value = doGet(initKey_);
      auto buf = reinterpret_cast<const char*>(value.data());
      auto len = value.size();
      int numWorkersCompleted = std::stoi(std::string(buf, len));
      if (numWorkersCompleted >= static_cast<int>(*numWorkers_)) {
        break;
      }
      const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
          std::chrono::steady_clock::now() - start);
      if (timeout_ != kNoTimeout && elapsed > timeout_) {
        C10_THROW_ERROR(
            DistStoreError,
            fmt::format(
                "Timed out after {} seconds waiting for clients. {}/{} clients joined.",
                elapsed.count(),
                numWorkersCompleted,
                *numWorkers_));
      }
      /* sleep override */
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
}

void TCPStore::validate() {
  const std::lock_guard<std::mutex> lock(activeOpLock_);
  detail::SendBuffer buffer(*client_, detail::QueryType::VALIDATE);
  buffer.appendValue<std::uint32_t>(c10d::detail::validationMagicNumber);
  buffer.flush();
}

void TCPStore::ping() {
  const std::lock_guard<std::mutex> lock(activeOpLock_);
  detail::SendBuffer buffer(*client_, detail::QueryType::PING);

  const uint32_t nonce = getpid();
  buffer.appendValue<std::uint32_t>(nonce);
  buffer.flush();

  uint32_t returnedNonce = client_->receiveValue<std::uint32_t>();
  if (returnedNonce == detail::tlsRequiredMagicNumber) {
    C10_THROW_ERROR(
        DistStoreError,
        "Server requires TLS. Set tls_cert, tls_key and tls_ca, or tls_psk, "
        "or the matching TORCH_TCPSTORE_TLS_* environment variables on the "
        "client.");
  }
  if (nonce != returnedNonce) {
    C10_THROW_ERROR(
        DistNetworkError,
        fmt::format(
            "Ping failed, invalid value returned from server. Expected: {}, Got: {}",
            nonce,
            returnedNonce));
  }
}

void TCPStore::_splitSet(
    const std::string& key,
    const std::vector<uint8_t>& data) {
  const std::lock_guard<std::mutex> lock(activeOpLock_);
  detail::SendBuffer buffer(*client_, detail::QueryType::SET);
  buffer.appendString(keyPrefix_ + key);
  buffer.flush();
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));
  buffer.appendBytes(data);
  buffer.flush();
}

void TCPStore::set(const std::string& key, const std::vector<uint8_t>& data) {
  STATIC_SCOPED_WAIT_COUNTER(pytorch.wait_counter.TCPStore__set);
  const std::lock_guard<std::mutex> lock(activeOpLock_);
  detail::SendBuffer buffer(*client_, detail::QueryType::SET);
  buffer.appendString(keyPrefix_ + key);
  buffer.appendBytes(data);
  buffer.flush();
}

std::vector<uint8_t> TCPStore::compareSet(
    const std::string& key,
    const std::vector<uint8_t>& expectedValue,
    const std::vector<uint8_t>& desiredValue) {
  STATIC_SCOPED_WAIT_COUNTER(pytorch.wait_counter.TCPStore__compareSet);
  const std::lock_guard<std::mutex> lock(activeOpLock_);
  detail::SendBuffer buffer(*client_, detail::QueryType::COMPARE_SET);
  buffer.appendString(keyPrefix_ + key);
  buffer.appendBytes(expectedValue);
  buffer.appendBytes(desiredValue);
  buffer.flush();

  return client_->receiveBits();
}

std::vector<uint8_t> TCPStore::get(const std::string& key) {
  STATIC_SCOPED_WAIT_COUNTER(pytorch.wait_counter.TCPStore__get);
  const std::lock_guard<std::mutex> lock(activeOpLock_);
  return doGet(keyPrefix_ + key);
}

std::vector<uint8_t> TCPStore::doGet(const std::string& key) {
  doWait(key, timeout_);
  detail::SendBuffer buffer(*client_, detail::QueryType::GET);
  buffer.appendString(key);
  buffer.flush();

  return client_->receiveBits();
}

int64_t TCPStore::add(const std::string& key, int64_t value) {
  STATIC_SCOPED_WAIT_COUNTER(pytorch.wait_counter.TCPStore__add);
  const std::lock_guard<std::mutex> lock(activeOpLock_);
  return incrementValueBy(keyPrefix_ + key, value);
}

bool TCPStore::deleteKey(const std::string& key) {
  STATIC_SCOPED_WAIT_COUNTER(pytorch.wait_counter.TCPStore__delete);
  const std::lock_guard<std::mutex> lock(activeOpLock_);
  detail::SendBuffer buffer(*client_, detail::QueryType::DELETE_KEY);
  buffer.appendString(keyPrefix_ + key);
  buffer.flush();

  auto numDeleted = client_->receiveValue<std::int64_t>();
  return numDeleted == 1;
}

int64_t TCPStore::incrementValueBy(const std::string& key, int64_t delta) {
  detail::SendBuffer buff(*client_, detail::QueryType::ADD);
  buff.appendString(key);
  buff.appendValue<std::int64_t>(delta);
  buff.flush();

  return client_->receiveValue<std::int64_t>();
}

int64_t TCPStore::getNumKeys() {
  const std::lock_guard<std::mutex> lock(activeOpLock_);
  detail::SendBuffer buffer(*client_, detail::QueryType::GETNUMKEYS);
  buffer.flush();

  return client_->receiveValue<std::int64_t>();
}

bool TCPStore::check(const std::vector<std::string>& keys) {
  STATIC_SCOPED_WAIT_COUNTER(pytorch.wait_counter.TCPStore__check);
  const std::lock_guard<std::mutex> lock(activeOpLock_);
  detail::SendBuffer buffer(*client_, detail::QueryType::CHECK);
  buffer.appendValue(keys.size());

  for (const std::string& key : keys) {
    buffer.appendString(keyPrefix_ + key);
  }
  buffer.flush();

  auto response = client_->receiveValue<detail::CheckResponseType>();
  if (response == detail::CheckResponseType::READY) {
    return true;
  }
  if (response == detail::CheckResponseType::NOT_READY) {
    return false;
  }
  TORCH_CHECK_WITH(
      DistStoreError, false, "ready or not_ready response expected");
}

void TCPStore::wait(const std::vector<std::string>& keys) {
  wait(keys, timeout_);
}

void TCPStore::wait(
    const std::vector<std::string>& keys,
    const std::chrono::milliseconds& timeout) {
  STATIC_SCOPED_WAIT_COUNTER(pytorch.wait_counter.TCPStore__wait);
  const std::lock_guard<std::mutex> lock(activeOpLock_);
  std::vector<std::string> prefixedKeys{};
  prefixedKeys.reserve(keys.size());
  for (const std::string& key : keys) {
    prefixedKeys.emplace_back(keyPrefix_ + key);
  }

  doWait(prefixedKeys, timeout);
}

void TCPStore::checkLeaseSupport() {
  if (!supportsLeases_.has_value()) {
    detail::SendBuffer probe(*client_, detail::QueryType::PING);
    probe.appendValue(detail::kLeaseCapabilityProbe);
    probe.flush();
    const uint32_t response = client_->receiveValue<uint32_t>();
    TORCH_CHECK_WITH(
        DistNetworkError,
        response == detail::kLeaseCapabilityProbe ||
            response == detail::kLeaseCapabilityReply,
        "Invalid TCPStore lease capability response");
    supportsLeases_ = response == detail::kLeaseCapabilityReply;
  }
  TORCH_CHECK_WITH(
      DistStoreError, *supportsLeases_, "TCPStore server does not support leases");
}

namespace {

uint32_t encodeLeaseTtl(std::chrono::milliseconds ttl) {
  TORCH_CHECK(
      ttl.count() > 0 && ttl.count() <= std::numeric_limits<uint32_t>::max(),
      "TCPStore lease TTL must fit in a positive uint32 millisecond count");
  return static_cast<uint32_t>(ttl.count());
}

} // namespace

std::optional<uint64_t> TCPStore::acquireLease(
    const std::string& name,
    const std::string& requestId,
    std::chrono::milliseconds ttl) {
  TORCH_CHECK(!name.empty() && !requestId.empty(), "Lease name and request ID are required");
  const uint32_t wireTtl = encodeLeaseTtl(ttl);
  std::lock_guard<std::mutex> lock(activeOpLock_);
  checkLeaseSupport();
  detail::SendBuffer request(*client_, detail::QueryType::LEASE);
  request.appendValue(detail::LeaseAction::ACQUIRE);
  request.appendString(name);
  request.appendString(requestId);
  request.appendValue(wireTtl);
  request.flush();
  const uint64_t token = client_->receiveValue<uint64_t>();
  return token == 0 ? std::nullopt : std::optional<uint64_t>{token};
}

bool TCPStore::renewLease(
    const std::string& name, uint64_t token, std::chrono::milliseconds ttl) {
  TORCH_CHECK(!name.empty() && token != 0, "Lease name and fencing token are required");
  const uint32_t wireTtl = encodeLeaseTtl(ttl);
  std::lock_guard<std::mutex> lock(activeOpLock_);
  checkLeaseSupport();
  detail::SendBuffer request(*client_, detail::QueryType::LEASE);
  request.appendValue(detail::LeaseAction::RENEW);
  request.appendString(name);
  request.appendValue(token);
  request.appendValue(wireTtl);
  request.flush();
  return client_->receiveValue<uint64_t>() != 0;
}

bool TCPStore::releaseLease(const std::string& name, uint64_t token) {
  TORCH_CHECK(!name.empty() && token != 0, "Lease name and fencing token are required");
  std::lock_guard<std::mutex> lock(activeOpLock_);
  checkLeaseSupport();
  detail::SendBuffer request(*client_, detail::QueryType::LEASE);
  request.appendValue(detail::LeaseAction::RELEASE);
  request.appendString(name);
  request.appendValue(token);
  request.flush();
  return client_->receiveValue<uint64_t>() != 0;
}

bool TCPStore::fencedSet(
    const std::string& name,
    uint64_t token,
    const std::string& key,
    const std::vector<uint8_t>& value) {
  TORCH_CHECK(
      !name.empty() && token != 0,
      "Lease name and fencing token are required");
  std::lock_guard<std::mutex> lock(activeOpLock_);
  checkLeaseSupport();
  detail::SendBuffer request(*client_, detail::QueryType::LEASE);
  request.appendValue(detail::LeaseAction::FENCED_SET);
  request.appendString(name);
  request.appendValue(token);
  request.appendString(keyPrefix_ + key);
  request.appendBytes(value);
  request.flush();
  return client_->receiveValue<uint64_t>() != 0;
}

void TCPStore::doWait(
    c10::ArrayRef<std::string> keys,
    std::chrono::milliseconds timeout) {
  {
    detail::SendBuffer buffer(*client_, detail::QueryType::WAIT);
    buffer.appendValue(keys.size());
    for (const std::string& key : keys) {
      buffer.appendString(key);
    }
    buffer.flush();
  }

  auto response_opt =
      client_->receiveValueWithTimeout<detail::WaitResponseType>(timeout);
  if (response_opt.has_value()) {
    if (response_opt != detail::WaitResponseType::STOP_WAITING) {
      TORCH_CHECK_WITH(
          DistStoreError, false, "Stop_waiting response is expected");
    }
    return;
  }
  // this is the cancel wait timeout, once here we expect the server to respond
  // in a timely fashion
  {
    detail::SendBuffer buffer(*client_, detail::QueryType::CANCEL_WAIT);
    buffer.flush();
  }

  auto response = client_->receiveValue<detail::WaitResponseType>();
  // this can happen if the server responds before we cancel, just ignore it
  if (response != detail::WaitResponseType::WAIT_CANCELED) {
    if (response != detail::WaitResponseType::STOP_WAITING) {
      TORCH_CHECK_WITH(
          DistStoreError, false, "Stop_waiting response is expected");
    }

    response = client_->receiveValue<detail::WaitResponseType>(); // ignore
    if (response != detail::WaitResponseType::WAIT_CANCELED) {
      TORCH_CHECK_WITH(
          DistStoreError, false, "wait_canceled response is expected");
    }
  }
  C10_THROW_ERROR(
      DistStoreError,
      fmt::format(
          "wait timeout after {}ms, keys: {}",
          timeout.count(),
          fmt::join(keys, ", ")));
}

void TCPStore::append(
    const std::string& key,
    const std::vector<uint8_t>& data) {
  STATIC_SCOPED_WAIT_COUNTER(pytorch.wait_counter.TCPStore__append);
  const std::lock_guard<std::mutex> lock(activeOpLock_);
  detail::SendBuffer buffer(*client_, detail::QueryType::APPEND);
  buffer.appendString(keyPrefix_ + key);
  buffer.appendBytes(data);
  buffer.flush();
}

std::vector<std::vector<uint8_t>> TCPStore::multiGet(
    const std::vector<std::string>& keys) {
  STATIC_SCOPED_WAIT_COUNTER(pytorch.wait_counter.TCPStore__multiGet);
  const std::lock_guard<std::mutex> lock(activeOpLock_);
  std::vector<std::string> prefixedKeys;
  prefixedKeys.reserve(keys.size());
  for (const std::string& key : keys) {
    prefixedKeys.emplace_back(keyPrefix_ + key);
  }
  doWait(prefixedKeys, timeout_);

  detail::SendBuffer buffer(*client_, detail::QueryType::MULTI_GET);
  buffer.appendValue(keys.size());
  for (auto& key : prefixedKeys) {
    buffer.appendString(key);
  }
  buffer.flush();

  std::vector<std::vector<uint8_t>> result;
  result.reserve(keys.size());
  for ([[maybe_unused]] const auto _ : c10::irange(keys.size())) {
    result.emplace_back(client_->receiveBits());
  }
  return result;
}

void TCPStore::multiSet(
    const std::vector<std::string>& keys,
    const std::vector<std::vector<uint8_t>>& values) {
  STATIC_SCOPED_WAIT_COUNTER(pytorch.wait_counter.TCPStore__multiSet);
  TORCH_CHECK_WITH(
      DistStoreError,
      keys.size() == values.size(),
      "multiSet keys and values vectors must be of same size");
  const std::lock_guard<std::mutex> lock(activeOpLock_);

  detail::SendBuffer buffer(*client_, detail::QueryType::MULTI_SET);
  buffer.appendValue<std::int64_t>(static_cast<int64_t>(keys.size()));
  for (auto i : c10::irange(keys.size())) {
    buffer.appendString(keyPrefix_ + keys[i]);
    buffer.appendBytes(values[i]);
  }
  buffer.flush();
}

void TCPStore::queuePush(
    const std::string& key,
    const std::vector<uint8_t>& data) {
  STATIC_SCOPED_WAIT_COUNTER(pytorch.wait_counter.TCPStore__queuePush);

  const std::lock_guard<std::mutex> lock(activeOpLock_);

  detail::SendBuffer buffer(*client_, detail::QueryType::QUEUE_PUSH);
  buffer.appendString(keyPrefix_ + key);
  buffer.appendBytes(data);
  buffer.flush();
}

std::vector<uint8_t> TCPStore::queuePop(const std::string& key, bool block) {
  STATIC_SCOPED_WAIT_COUNTER(pytorch.wait_counter.TCPStore__queuePop);

  const std::lock_guard<std::mutex> lock(activeOpLock_);

  if (block) {
    doWait(keyPrefix_ + key, timeout_);
  }

  detail::SendBuffer buffer(*client_, detail::QueryType::QUEUE_POP);
  buffer.appendString(keyPrefix_ + key);
  buffer.flush();

  auto keys = client_->receiveValue<int64_t>();
  TORCH_CHECK_WITH(DistQueueEmptyError, keys > 0, "queue is empty");

  return client_->receiveBits();
}

int64_t TCPStore::queueLen(const std::string& key) {
  STATIC_SCOPED_WAIT_COUNTER(pytorch.wait_counter.TCPStore__queueLen);

  const std::lock_guard<std::mutex> lock(activeOpLock_);

  detail::SendBuffer buffer(*client_, detail::QueryType::QUEUE_LEN);
  buffer.appendString(keyPrefix_ + key);
  buffer.flush();

  return client_->receiveValue<int64_t>();
}

std::vector<std::string> TCPStore::listKeys() {
  STATIC_SCOPED_WAIT_COUNTER(pytorch.wait_counter.TCPStore__list);

  const std::lock_guard<std::mutex> lock(activeOpLock_);

  detail::SendBuffer buffer(*client_, detail::QueryType::LIST_KEYS);
  buffer.flush();

  auto numKeys = client_->receiveValue<int64_t>();
  std::vector<std::string> keys;
  keys.reserve(numKeys);
  for (auto i = 0; i < numKeys; ++i) {
    auto bits = client_->receiveBits();
    std::string str(bits.begin(), bits.end());
    if (str.starts_with(keyPrefix_)) {
      str = str.substr(keyPrefix_.size());
    } else {
      continue;
    }
    keys.emplace_back(str);
  }
  return keys;
}

void TCPStore::barrier(
    const std::string& key,
    int64_t world_size,
    const std::chrono::milliseconds& timeout) {
  STATIC_SCOPED_WAIT_COUNTER(pytorch.wait_counter.TCPStore__barrier);
  const std::lock_guard<std::mutex> lock(activeOpLock_);

  detail::SendBuffer buffer(*client_, detail::QueryType::BARRIER);
  buffer.appendString(keyPrefix_ + key);
  buffer.appendValue<int64_t>(world_size);
  buffer.flush();

  auto response_opt =
      client_->receiveValueWithTimeout<detail::WaitResponseType>(timeout);
  if (response_opt.has_value()) {
    if (response_opt != detail::WaitResponseType::STOP_WAITING) {
      TORCH_CHECK_WITH(
          DistStoreError, false, "Stop_waiting response is expected");
    }
    return;
  }

  // Timeout occurred - send cancel and handle response
  {
    detail::SendBuffer cancelBuffer(*client_, detail::QueryType::CANCEL_WAIT);
    cancelBuffer.flush();
  }

  auto response = client_->receiveValue<detail::WaitResponseType>();
  // This can happen if the server responds before we cancel
  if (response != detail::WaitResponseType::WAIT_CANCELED) {
    if (response != detail::WaitResponseType::STOP_WAITING) {
      TORCH_CHECK_WITH(
          DistStoreError, false, "Stop_waiting response is expected");
    }
    // Wait for the cancel acknowledgment
    response = client_->receiveValue<detail::WaitResponseType>();
    if (response != detail::WaitResponseType::WAIT_CANCELED) {
      TORCH_CHECK_WITH(
          DistStoreError, false, "wait_canceled response is expected");
    }
  }

  C10_THROW_ERROR(
      DistStoreError,
      fmt::format("barrier timeout after {}ms, key: {}", timeout.count(), key));
}

bool TCPStore::hasExtendedApi() const {
  return true;
}

std::string TCPStore::repr() const {
  auto clientRepr = client_ ? client_->repr() : "<nullptr>";
  auto serverRepr = server_ ? server_->repr() : "<nullptr>";
  return fmt::format("TCPStore(client={}, server={})", clientRepr, serverRepr);
}

} // namespace c10d
