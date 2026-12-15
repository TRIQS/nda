// Copyright (c) 2026--present, The Simons Foundation
// This file is part of TRIQS/nda and is licensed under the Apache License, Version 2.0.
// SPDX-License-Identifier: Apache-2.0
// See LICENSE in the root of this distribution for details.

#include "./test_common.hpp"

#include <nda/mem/alias.hpp>

#include <span>

using nda::range;
using nda::mem::detail::buffer_aliasing;

TEST(NDA, BufferAliasingOwners) {
  using nda::mem::detail::is_owning_array_v;
  nda::array<int, 1> a(3), empty;
  nda::stack_array<int, 3> stack;
  static_assert(is_owning_array_v<decltype(a)>);
  static_assert(is_owning_array_v<decltype(stack)>);
  static_assert(is_owning_array_v<nda::array<int, 1, nda::C_layout, nda::sso<4>>>);
  static_assert(not is_owning_array_v<decltype(a())>);
  EXPECT_FALSE(buffer_aliasing(empty, empty));
  EXPECT_FALSE(buffer_aliasing(a, stack));
  EXPECT_TRUE(buffer_aliasing(a, a()));

  nda::array<int, 1, nda::C_layout, nda::shared> shared(a.indexmap(), a.storage());
  static_assert(not is_owning_array_v<decltype(shared)>);
  EXPECT_TRUE(buffer_aliasing(a, shared));
}

TEST(NDA, BufferAliasing) {
  nda::array<int, 1> a(6), b(6);
  auto v = a(range(1, 4));
  EXPECT_TRUE(buffer_aliasing(a, a));
  EXPECT_FALSE(buffer_aliasing(a, b));
  EXPECT_TRUE(buffer_aliasing(v, a(range(3, 6))));
  EXPECT_FALSE(buffer_aliasing(v, a(range(4, 6))));
  EXPECT_FALSE(buffer_aliasing(v, a(range(2, 2))));
}

TEST(NDA, BufferAliasingRawPointer) {
  nda::array<int, 1> a(6);
  nda::array_view<int, 1> raw({2}, a.data() + 1);
  EXPECT_TRUE(buffer_aliasing(a, raw));
  EXPECT_FALSE(buffer_aliasing(raw, a(range(3, 6))));

  auto bytes = std::as_bytes(std::span{a.data(), 1});
  nda::array_const_view<std::byte, 1> last_byte({1}, &bytes.back());
  EXPECT_TRUE(buffer_aliasing(a(range(0, 1)), last_byte));
  EXPECT_FALSE(buffer_aliasing(a(range(1, 2)), last_byte));
}

TEST(NDA, BufferAliasingNegativeStride) {
  nda::array<int, 2> a(3, 4);
  auto v = a(range(2, 0, -1), range(1, 3));
  EXPECT_TRUE(buffer_aliasing(v, a(1, range(0, 2))));
  EXPECT_FALSE(buffer_aliasing(v, a(0, range::all)));
}
