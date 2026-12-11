#include <gtest/gtest.h>

#include <c10/util/irange.h>
#include <torch/csrc/jit/frontend/source_range.h>

#include <regex>

using namespace ::testing;
using namespace ::torch::jit;

std::vector<StringCordView> sampleStringCordViews() {
  std::vector<StringCordView> result;

  std::vector<std::shared_ptr<std::string>> strings;
  strings.push_back(std::make_shared<std::string>("hello world"));
  strings.push_back(std::make_shared<std::string>("nihaoma"));

  std::vector<std::string_view> pieces{*strings[0], *strings[1]};

  result.emplace_back(std::move(pieces), std::move(strings));
  pieces = {"hello worldnihaoma"};
  strings.clear();
  result.emplace_back(std::move(pieces), std::move(strings));
  return result;
}

TEST(SourceRangeTest, test_find) {
  for (const auto& view : sampleStringCordViews()) {
    auto x = view.find("rldni", 0);
    EXPECT_EQ(x, 8) << view.str();
    EXPECT_EQ(view.find("ello", 0), 1);
  }
}

TEST(SourceRangeTest, test_find_regex) {
  for (const auto& view : sampleStringCordViews()) {
    size_t length = 0;
    EXPECT_EQ(view.find_regex("l+d", 3, &length), 9);
    EXPECT_EQ(length, 2);
    EXPECT_EQ(view.find_regex("hello", 1), std::string::npos);
    EXPECT_EQ(view.find_regex("^hello", 1), std::string::npos);
    EXPECT_EQ(view.find_regex("\\bello", 1), std::string::npos);
    EXPECT_EQ(view.find("", 7), 7);
  }
}

TEST(SourceRangeTest, test_find_regex_matches_std_regex) {
  const std::string text = "ab abb a.b aab hello world, hello_world ab+ x";
  auto owned = std::make_shared<std::string>(text);
  const std::string_view all(*owned);
  const std::vector<StringCordView> views = {
      StringCordView({all}, {owned}),
      StringCordView(
          {all.substr(0, 7), all.substr(7, 20), all.substr(27)}, {owned})};
  for (const char* pattern :
       {"ab*",
        "ab?",
        "ab+",
        "ab{2}",
        "ab{0,2}",
        "ab{0}",
        "a\\.b",
        "a\\+",
        "(ab)+",
        "ab|hello",
        "a(b|a)",
        "hello_?world",
        "hello\\b",
        "wor.d",
        "^ab",
        "\\bworld",
        "zzz",
        ""}) {
    for (const size_t start : c10::irange(text.size() + 1)) {
      std::cmatch expected;
      const auto flags = start > 0 ? std::regex_constants::match_prev_avail
                                   : std::regex_constants::match_default;
      const bool found = std::regex_search(
          text.data() + start,
          text.data() + text.size(),
          expected,
          std::regex(pattern),
          flags);
      for (const auto& view : views) {
        size_t length = 0;
        const size_t pos = view.find_regex(pattern, start, &length);
        ASSERT_EQ(pos != std::string::npos, found) << pattern << " @ " << start;
        if (found) {
          EXPECT_EQ(pos, start + expected.position(0))
              << pattern << " @ " << start;
          EXPECT_EQ(length, expected.length(0)) << pattern << " @ " << start;
        }
      }
    }
  }
}

TEST(SourceRangeTest, test_substr) {
  for (const auto& view : sampleStringCordViews()) {
    auto x = view.substr(4, 10).str();
    EXPECT_EQ(x, view.str().substr(4, 10));
    EXPECT_EQ(view.substr(0, view.size()).str(), view.str());
    for (const auto start : c10::irange(view.size())) {
      for (const auto size : c10::irange(view.size())) {
        EXPECT_EQ(
            view.substr(start, size).str(), view.str().substr(start, size));
      }
    }
  }
}

TEST(SourceRangeTest, test_iter_simple) {
  for (const auto& view : sampleStringCordViews()) {
    EXPECT_NE(view.begin(), view.end());
    EXPECT_TRUE(view.begin().has_next());
    EXPECT_EQ(view.str(), std::string(view.begin(), view.end()));
  }
}

TEST(SourceRangeTest, test_iter) {
  int idx = 0;
  for (const auto& view : sampleStringCordViews()) {
    auto iter = view.iter_for_pos(5);
    EXPECT_EQ(*iter, ' ');
    if (idx++ == 0) {
      EXPECT_EQ(iter.rest_line(), " world");
    } else {
      EXPECT_EQ(iter.rest_line(), " worldnihaoma");
    }
    EXPECT_EQ(*iter.next_iter(), 'w');
    EXPECT_EQ(iter.pos(), 5);
    iter = view.iter_for_pos(13);
    EXPECT_EQ(iter.pos(), 13);
  }
}

TEST(SourceRangeTest, test_iter_advance) {
  std::vector<std::shared_ptr<std::string>> strings;
  for (const auto* piece : {"hello", "world", "12345"}) {
    strings.push_back(std::make_shared<std::string>(piece));
  }
  StringCordView view({*strings[0], *strings[1], *strings[2]}, strings);
  const std::string expected = view.str();
  for (const auto start : c10::irange(expected.size() + 1)) {
    for (const auto num : c10::irange(expected.size() + 3)) {
      auto iter = view.iter_for_pos(start);
      iter += num;
      const auto target = std::min(start + num, expected.size());
      if (target == expected.size()) {
        EXPECT_FALSE(iter.has_next()) << start << " + " << num;
      } else {
        ASSERT_TRUE(iter.has_next()) << start << " + " << num;
        EXPECT_EQ(iter.pos(), target) << start << " + " << num;
        EXPECT_EQ(*iter, expected[target]) << start << " + " << num;
      }
    }
  }
}

TEST(SourceRangeTest, test_empty_pieces) {
  auto owned = std::make_shared<std::string>("hello");
  StringCordView view({"", *owned, "", "world"}, {owned});
  EXPECT_EQ(view.substr(0, 5).str(), "hello");
  EXPECT_EQ(*view.iter_for_pos(7), 'r');
}

TEST(SourceRangeTest, test_single_piece_advance_clamps) {
  StringCordView view({std::string_view("hello")}, {});
  auto iter = view.begin();
  iter += 100;
  EXPECT_FALSE(iter.has_next());
}

TEST(SourceRangeTest, SimpleString) {
  Source src("hello");
  EXPECT_EQ(src.num_lines(), 1);
  EXPECT_EQ(src.get_line(0), "hello");
  EXPECT_EQ(src.text_str().str(), "hello");
}
