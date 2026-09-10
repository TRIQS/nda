// Copyright (c) 2020--present, The Simons Foundation
// This file is part of TRIQS/nda and is licensed under the Apache License, Version 2.0.
// SPDX-License-Identifier: Apache-2.0
// See LICENSE in the root of this distribution for details.

#include "./test_common.hpp"

#include <nda/gtest_tools.hpp>
#include <nda/nda.hpp>

#include <array>
#include <iostream>
#include <type_traits>
#include <utility>

// Dummy type for constructing a bar object.
struct foo {
  int i = 0;
};

// Dummy type for testing move semantics.
struct bar {
  int j = 0;
  bar(foo &&f) : j(f.i) { f.i = 0; }
};

TEST(NDA, ArrayAdapterBasics) {
  // test some basic functionality of the array adapter
  auto f       = [](long i, long j) { return i + 2 * j; };
  auto adapter = nda::array_adapter{std::array{2, 2}, f};

  // check that the adapter satisfies the ArrayOfRank concept
  static_assert(nda::ArrayOfRank<decltype(adapter), 2>);

  // initialize an array from the adapter
  auto A = nda::array<long, 2>{adapter};
  EXPECT_EQ_ARRAY(A, (nda::array<long, 2>{{0, 2}, {1, 3}}));

  // use the adapter in an algorithm
  EXPECT_EQ(nda::sum(adapter), nda::sum(A));

  // output the adapter
  std::cout << adapter << std::endl;
}

enum unscoped_enum { e0, e1 };

TEST(NDA, ArrayAdapterRejectsNonIndexArguments) {
  auto adapter    = nda::array_adapter{std::array{2, 2}, [](long i, long j) { return i + 2 * j; }};
  using adapter_t = decltype(adapter);

  static_assert(std::is_invocable_v<adapter_t const &, int, long>);
  static_assert(std::is_invocable_v<adapter_t const &, unsigned, short>);

  static_assert(not std::is_invocable_v<adapter_t const &, unscoped_enum, long>);
  static_assert(not std::is_invocable_v<adapter_t const &, long, unscoped_enum>);
  static_assert(not std::is_invocable_v<adapter_t const &, bool, long>);
  static_assert(not std::is_invocable_v<adapter_t const &, char, long>);
  static_assert(not std::is_invocable_v<adapter_t const &, long, double>);
}

TEST(NDA, ArrayAdapterConvertsArgumentsToLong) {
  auto adapter = nda::array_adapter{std::array{2, 2}, [](auto i, auto j) {
                                      static_assert(std::is_same_v<decltype(i), long> and std::is_same_v<decltype(j), long>);
                                      return i + 2 * j;
                                    }};
  EXPECT_EQ(adapter(1, 1), 3);
  EXPECT_EQ(adapter(1u, static_cast<short>(0)), 1);
}

TEST(NDA, ArrayAdapterMoveElements) {
  // test moving elements from one array to another using an array adapter
  nda::array<foo, 2> A_foo(2, 2);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) A_foo(i, j).i = 1 + i + 10 * j;

  auto f     = [&A_foo](long i, long j) { return bar{std::move(A_foo(i, j))}; };
  auto A_bar = nda::array<bar, 2>{nda::array_adapter{std::array{2, 2}, f}};

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      EXPECT_EQ(A_foo(i, j).i, 0);
      EXPECT_EQ(A_bar(i, j).j, (1 + i + 10 * j));
    }
  }
}

TEST(NDA, ArrayAdapterMoveElements2) {
  // test moving elements from one array to another using nda::map instead of an array adapter
  nda::array<foo, 2> A_foo(2, 2);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) A_foo(i, j).i = 1 + i + 10 * j;

  nda::array<bar, 2> A_bar = nda::map([](auto &&a) { return bar{std::move(std::forward<foo>(a))}; })(A_foo);

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      EXPECT_EQ(A_foo(i, j).i, 0);
      EXPECT_EQ(A_bar(i, j).j, (1 + i + 10 * j));
    }
  }
}
