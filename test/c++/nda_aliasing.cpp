// Copyright (c) 2026--present, The Simons Foundation
// This file is part of TRIQS/nda and is licensed under the Apache License, Version 2.0.
// SPDX-License-Identifier: Apache-2.0
// See LICENSE in the root of this distribution for details.

#include "./test_common.hpp"

#include <algorithm>
#include <span>

using nda::range;
using nda::mem::aliasing;
using nda::mem::detect_aliasing;

TEST(NDA, AliasingOwners) {
  nda::array<int, 1> a(3), b(3), empty;
  nda::stack_array<int, 3> stack;
  nda::array<int, 1, nda::C_layout, nda::sso<4>> small(3);
  nda::array<int, 1, nda::C_layout, nda::shared> shared(a.indexmap(), a.storage());

  EXPECT_EQ(detect_aliasing(empty, empty), aliasing::disjoint);
  EXPECT_EQ(detect_aliasing(a, b), aliasing::disjoint);
  EXPECT_EQ(detect_aliasing(a, stack), aliasing::disjoint);
  EXPECT_EQ(detect_aliasing(a, small), aliasing::disjoint);
  EXPECT_EQ(detect_aliasing(a, a), aliasing::in_place);
  EXPECT_EQ(detect_aliasing(a, a()), aliasing::in_place);
  EXPECT_EQ(detect_aliasing(a, shared), aliasing::in_place);
}

TEST(NDA, AliasingSlices) {
  nda::array<int, 1> a(6);
  auto v = a(range(1, 4));
  EXPECT_EQ(detect_aliasing(v, a(range(1, 4))), aliasing::in_place);
  EXPECT_EQ(detect_aliasing(v, a(range(3, 6))), aliasing::may_overlap);
  EXPECT_EQ(detect_aliasing(v, a(range(4, 6))), aliasing::disjoint);
  EXPECT_EQ(detect_aliasing(v, a(range(2, 2))), aliasing::disjoint);

  auto even = a(range(0, 6, 2)), odd = a(range(1, 6, 2));
  EXPECT_EQ(detect_aliasing(even, odd), aliasing::may_overlap);
}

TEST(NDA, AliasingRawPointer) {
  nda::array<int, 1> a(6);
  nda::array_view<int, 1> raw({2}, a.data() + 1);
  EXPECT_EQ(detect_aliasing(a, raw), aliasing::may_overlap);
  EXPECT_EQ(detect_aliasing(raw, a(range(3, 6))), aliasing::disjoint);

  auto bytes = std::as_bytes(std::span{a.data(), 1});
  nda::array_const_view<std::byte, 1> last_byte({1}, &bytes.back());
  EXPECT_EQ(detect_aliasing(a(range(0, 1)), last_byte), aliasing::may_overlap);
  EXPECT_EQ(detect_aliasing(a(range(1, 2)), last_byte), aliasing::disjoint);
}

TEST(NDA, AliasingNegativeStride) {
  nda::array<int, 2> a(3, 4);
  auto v = a(range(2, 0, -1), range(1, 3));
  EXPECT_EQ(detect_aliasing(v, v), aliasing::in_place);
  EXPECT_EQ(detect_aliasing(v, a(1, range(0, 2))), aliasing::may_overlap);
  EXPECT_EQ(detect_aliasing(v, a(0, range::all)), aliasing::disjoint);
}

TEST(NDA, AliasingIndexMapping) {
  nda::array<int, 2> a(2, 2);
  EXPECT_EQ(detect_aliasing(a, nda::transpose(a)), aliasing::may_overlap);

  nda::array_const_view<int, 2> repeated({{2, 2}, {1, 1}}, a.data());
  EXPECT_EQ(detect_aliasing(a, repeated), aliasing::may_overlap);

  nda::array_view<int, 2> row({{1, 2}, {4, 1}}, a.data());
  EXPECT_EQ(detect_aliasing(row, a(range(0, 1), range::all)), aliasing::may_overlap);
}

TEST(NDA, AliasingCombination) {
  constexpr aliasing levels[] = {aliasing::disjoint, aliasing::in_place, aliasing::may_overlap};
  for (auto lhs : levels)
    for (auto rhs : levels) EXPECT_EQ(lhs | rhs, std::max(lhs, rhs));
}

TEST(NDA, AliasingExpressionOperands) {
  nda::array<int, 1> a(5), b(2);
  auto dst = a(range(1, 3)), adjacent = a(range(3, 5)), shifted = a(range(0, 2));

  EXPECT_EQ(detect_aliasing(dst, -adjacent), aliasing::disjoint);
  EXPECT_EQ(detect_aliasing(dst, -dst), aliasing::in_place);
  EXPECT_EQ(detect_aliasing(dst, -shifted), aliasing::may_overlap);

  EXPECT_EQ(detect_aliasing(dst, adjacent + b), aliasing::disjoint);
  EXPECT_EQ(detect_aliasing(dst, b + 1), aliasing::disjoint);
  EXPECT_EQ(detect_aliasing(dst, dst + 1), aliasing::in_place);
  EXPECT_EQ(detect_aliasing(dst, 2 * b - dst), aliasing::in_place);
  EXPECT_EQ(detect_aliasing(dst, b + shifted), aliasing::may_overlap);
  EXPECT_EQ(detect_aliasing(dst, shifted + b), aliasing::may_overlap);
  EXPECT_EQ(detect_aliasing(dst, adjacent + shifted), aliasing::may_overlap);
  EXPECT_EQ(detect_aliasing(dst, dst + a(range(0, 2))), aliasing::may_overlap);
  EXPECT_EQ(detect_aliasing(dst, b + (-dst)), aliasing::in_place);
  EXPECT_EQ(detect_aliasing(dst, -(b + shifted)), aliasing::may_overlap);
}

TEST(NDA, AliasingMappedExpressions) {
  nda::array<int, 1> a{1, 2, 3}, b{1, 0};
  auto dst = a(range(1, 3)), shifted = a(range(0, 2));
  auto add_three = nda::map([](int x, int y, int z) { return x + y + z; });
  EXPECT_EQ(detect_aliasing(dst, add_three(b, b, b)), aliasing::disjoint);
  EXPECT_EQ(detect_aliasing(dst, -add_three(b, dst + b, b)), aliasing::in_place);
  EXPECT_EQ(detect_aliasing(dst, add_three(b, dst, shifted)), aliasing::may_overlap);

  auto scale = nda::map([factor = 2](int x) { return factor * x; });
  EXPECT_EQ(detect_aliasing(dst, scale(b)), aliasing::disjoint);
  EXPECT_EQ(detect_aliasing(dst, scale(dst)), aliasing::in_place);
  EXPECT_EQ(detect_aliasing(dst, scale(shifted)), aliasing::may_overlap);
}

TEST(NDA, AliasingAdapter) {
  nda::array<int, 1> a(4), empty;
  auto indices = [](long i) { return i; };
  EXPECT_EQ(detect_aliasing(a, nda::array_adapter{a.shape(), indices}), aliasing::may_overlap);
  EXPECT_EQ(detect_aliasing(empty, nda::array_adapter{empty.shape(), indices}), aliasing::disjoint);
}

TEST(NDA, AliasingNestedViews) {
  nda::array<int, 1> a(4);
  nda::array<nda::array_view<int, 1>, 1> x(1), y(1);
  x(0).rebind(a());
  y(0).rebind(a());
  EXPECT_EQ(detect_aliasing(x, y), aliasing::disjoint);
  EXPECT_EQ(detect_aliasing(x(0), y(0)), aliasing::in_place);
}

TEST(NDA, AliasingNestedStackArray) {
  nda::array<nda::stack_array<int, 3>, 1> a(3);
  auto &inner = a(1);
  EXPECT_EQ(detect_aliasing(a, inner), aliasing::may_overlap);
  EXPECT_EQ(detect_aliasing(inner(), a()), aliasing::may_overlap);
  EXPECT_EQ(detect_aliasing(a(range(0, 1)), inner), aliasing::disjoint);
}

TEST(NDA, CustomAllocationId) {
  // A user-defined handle can have an unrelated alloc_id() method.
  struct handle : nda::mem::handle_borrowed<int> {
    int alloc_id() const noexcept { return 42; }
  };
  struct view : nda::array_view<int, 1> {
    using storage_t = handle;
    handle storage() const noexcept { return {nda::array_view<int, 1>::storage()}; }
  };

  nda::array<int, 1> a(3);
  view v{a()};
  nda::mem::handle_borrowed<int const> slice{v.storage(), 1};
  EXPECT_EQ(slice.alloc_id(), nullptr);
  EXPECT_EQ(detect_aliasing(a, v), aliasing::in_place);
}
