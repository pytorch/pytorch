#pragma once

#include <ATen/core/dispatch/OperatorOptions.h>

namespace torch::jit {

using AliasAnalysisKind = c10::AliasAnalysisKind;

constexpr inline c10::AliasAnalysisKind aliasAnalysisFromSchema() {
  return c10::AliasAnalysisKind::FROM_SCHEMA;
}

constexpr inline c10::AliasAnalysisKind aliasAnalysisConservative() {
  return c10::AliasAnalysisKind::CONSERVATIVE;
}

} // namespace torch::jit
