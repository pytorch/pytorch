/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "ActivityTraceInterface.h"
#include "ThrowUtil.h"
#include "output_base.h"

#include <fmt/format.h>
#include <algorithm>
#include <cctype>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

namespace KINETO_NAMESPACE {

class ActivityLoggerFactory {
 public:
  using FactoryFunc =
      std::function<std::unique_ptr<ActivityLogger>(const std::string& url)>;

  // Add a logger factory for a protocol prefix and trace format. Returns true
  // if a factory was already registered for the pair and is being overwritten.
  bool addProtocol(
      const std::string& protocol,
      TraceFormat format,
      FactoryFunc f) {
    auto key = std::make_pair(tolower(protocol), format);
    std::lock_guard<std::mutex> guard(mutex_);
    return !factories_.insert_or_assign(std::move(key), std::move(f)).second;
  }

  bool addProtocol(const std::string& protocol, FactoryFunc f) {
    return addProtocol(protocol, TraceFormat::ChromeJson, std::move(f));
  }

  // Create a logger, invoking the factory for the protocol specified in url
  // and the requested trace format.
  std::unique_ptr<ActivityLogger> makeLogger(
      const std::string& url,
      TraceFormat format = TraceFormat::ChromeJson) const {
    const std::string protocol = extractProtocol(url);
    FactoryFunc factory;
    {
      std::lock_guard<std::mutex> guard(mutex_);
      auto it = factories_.find(std::make_pair(tolower(protocol), format));
      if (it != factories_.end()) {
        factory = it->second;
      }
    }
    // Invoke the factory outside the lock so a user-supplied callback cannot
    // deadlock by re-entering the registry while mutex_ is held.
    if (factory) {
      return factory(stripProtocol(url));
    }
    if (format == TraceFormat::Perfetto) {
#ifndef KINETO_HAS_PERFETTO
      KINETO_THROW(
          std::invalid_argument,
          "Perfetto trace export support is not enabled in this build");
#else
      KINETO_THROW(
          std::invalid_argument,
          fmt::format(
              "No Perfetto logger registered for the {} protocol prefix",
              protocol));
#endif
    }
    KINETO_THROW(
        std::invalid_argument,
        fmt::format(
            "No logger registered for the {} protocol prefix", protocol));
  }

 private:
  static std::string tolower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
      return std::tolower(c);
    });
    return s;
  }

  static std::string extractProtocol(const std::string& url) {
    return url.substr(0, url.find("://"));
  }

  static std::string stripProtocol(const std::string& url) {
    size_t pos = url.find("://");
    return pos == url.npos ? url : url.substr(pos + 3);
  }

  std::map<std::pair<std::string, TraceFormat>, FactoryFunc> factories_;
  // registerLoggerFactory is public API and can run concurrently with trace
  // saves that call makeLogger; serialize all access to factories_.
  mutable std::mutex mutex_;
};

} // namespace KINETO_NAMESPACE
