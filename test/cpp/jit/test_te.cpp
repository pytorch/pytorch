#include <gtest/gtest.h>

#include <test/cpp/jit/test_utils.h>
#include <torch/csrc/jit/ir/irparser.h>
#include <torch/csrc/jit/passes/tensorexpr_fuser.h>
#include <torch/csrc/jit/tensorexpr/analysis.h>
#include <torch/csrc/jit/tensorexpr/eval.h>
#include <torch/csrc/jit/tensorexpr/ir_simplifier.h>

#include <iostream>

namespace torch {
namespace jit {

TEST(TETest, RemoveProfiling) {
  auto g = std::make_shared<Graph>();
  const auto graph_string = R"IR(
    graph(%a : Tensor,
          %b : bool):
      %1 : None = prim::Constant()
      %2 : Tensor? = prim::If(%b)
        block0():
          %3 : Tensor? = prim::profile[profiled_type=Tensor, seen_none=0](%1)
          -> (%3)
        block1():
          %4 : Tensor = prim::profile[profiled_type=Tensor, seen_none=0](%a)
          -> (%4)
      return (%2))IR";
  torch::jit::parseIR(graph_string, g.get());

  g->lint();
  RemoveProfileNodesAndSpecializeTypes(g);
  g->lint();

  testing::FileCheck()
      .check("prim::Constant")
      ->check("prim::If")
      ->check("block")
      ->check("block")
      ->check("return")
      ->run(*g);
}

TEST(TETest, SimplifyNestedConditionalExpressions) {
  using namespace tensorexpr;
  const VarHandle x("x", kInt);
  constexpr int depth = 100;
  ExprHandle expr = IntImm::make(-1);
  for (int i = depth - 1; i >= 0; --i) {
    const auto key = IntImm::make(i);
    const auto value = Add::make(key, IntImm::make(1));
    if (i % 2 == 0) {
      auto condition = CompareSelect::make(x, key, CompareSelectOperation::kEQ);
      expr = IfThenElse::make(condition, value, expr);
    } else {
      expr =
          CompareSelect::make(x, key, value, expr, CompareSelectOperation::kEQ);
    }
  }

  ExprEval<SimpleIREvaluator> eval(IRSimplifier::simplify(expr), x);
  EXPECT_EQ(eval.value<int>(0), 1);
  EXPECT_EQ(eval.value<int>(1), 2);
  EXPECT_EQ(eval.value<int>(depth - 1), depth);
  EXPECT_EQ(eval.value<int>(depth), -1);
}

TEST(TETest, SimplifyConditionalWithEqualExpandedBranches) {
  using namespace tensorexpr;
  const VarHandle condition("condition", kInt);
  const VarHandle x("x", kInt);
  const auto minus_one = IntImm::make(-1);
  const auto expr = IfThenElse::make(
      condition, Mul::make(minus_one, Mul::make(minus_one, x)), x);

  EXPECT_EQ(IRSimplifier::simplify(expr).node(), x.node());
  const auto difference = IRSimplifier::simplify(Sub::make(expr, x));
  const auto zero = to<IntImm>(difference.node());
  ASSERT_TRUE(zero);
  EXPECT_EQ(zero->value(), 0);
}

TEST(TETest, SimplifyConditionalUsingLoopBounds) {
  using namespace tensorexpr;
  constexpr int size = 4;
  const VarHandle i("i", kInt);
  const BufHandle out("out", {size}, kInt);
  const auto lhs = Add::make(i, IntImm::make(0));
  const auto value = CompareSelect::make(
      lhs,
      IntImm::make(size),
      IntImm::make(7),
      IntImm::make(9),
      CompareSelectOperation::kLT);
  auto loop = For::make(i, 0, size, Store::make(out, {i}, value));

  auto simplified = IRSimplifier::simplify(loop);
  ASSERT_TRUE(simplified);
  EXPECT_TRUE(NodeFinder<CompareSelect>::find(simplified).empty());
  auto stores = NodeFinder<Store>::find(simplified);
  ASSERT_EQ(stores.size(), 1);
  EXPECT_TRUE(immediateEquals(stores.front()->value(), 7));
}

} // namespace jit
} // namespace torch
