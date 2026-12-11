/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace libkineto {

struct ITraceActivity;

enum class TraceFormat {
  ChromeJson,
  Perfetto,
};

class ActivityTraceInterface {
 public:
  virtual ~ActivityTraceInterface() = default;
  virtual const std::vector<const ITraceActivity*>* activities() {
    return nullptr;
  }
  virtual void save([[maybe_unused]] const std::string& path) {}
  virtual void save(const std::string& path, TraceFormat format) {
    if (format == TraceFormat::ChromeJson) {
      save(path);
      return;
    }
    /* @allow-raw-throw: public header cannot include src/ThrowUtil.h. */
    throw std::invalid_argument(
        "Unsupported TraceFormat: this ActivityTraceInterface implementation "
        "only supports ChromeJson");
  }
};

} // namespace libkineto
