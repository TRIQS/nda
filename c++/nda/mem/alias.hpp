// Copyright (c) 2026--present, The Simons Foundation
// This file is part of TRIQS/nda and is licensed under the Apache License, Version 2.0.
// SPDX-License-Identifier: Apache-2.0
// See LICENSE in the root of this distribution for details.

/**
 * @file
 * @brief Provides aliasing checks for arrays and views.
 */

#pragma once

#include "./handle.hpp"
#include "../concepts.hpp"
#include "../declarations.hpp"
#include "../map.hpp"
#include "../traits.hpp"

#include <functional>
#include <tuple>
#include <type_traits>

namespace nda::mem {

  /// @ingroup mem_utils
  /// @brief Result of nda::mem::detect_aliasing.
  enum class aliasing { disjoint = 0, in_place = 1 << 0, may_overlap = in_place | (1 << 1) };

  /// @ingroup mem_utils
  /// @brief Return the more restrictive of two aliasing results.
  [[nodiscard]] constexpr aliasing operator|(aliasing lhs, aliasing rhs) noexcept { return aliasing(int(lhs) | int(rhs)); }

} // namespace nda::mem

namespace nda::mem::detail {

  // Address range [begin, end) of a nonempty array or view.
  struct address_range {
    void const *begin, *end;

    [[nodiscard]] bool overlaps(address_range other) const noexcept { return std::less<>{}(begin, other.end) and std::less<>{}(other.begin, end); }
  };

  template <MemoryArray A>
  [[nodiscard]] address_range get_address_range(A const &x) noexcept {
    long lo = 0, hi = 0;
    for (int i = 0; i < get_rank<A>; ++i) {
      auto const ext = (x.shape()[i] - 1) * x.indexmap().strides()[i];
      (ext < 0 ? lo : hi) += ext;
    }
    return {x.data() + lo, x.data() + hi + 1};
  }

  // Return the allocation ID or nullptr if unknown.
  template <MemoryArray A>
  [[nodiscard]] void const *get_alloc_id(A const &a) noexcept {
    if constexpr (requires(void const *id) {
                    { id = a.storage().alloc_id() } noexcept;
                  })
      return a.storage().alloc_id();
    else
      return nullptr;
  }

  template <MemoryArray A>
  inline constexpr bool is_owning_array_v = is_regular_v<A> and owns_storage_exclusively_v<typename A::storage_t> and Scalar<get_value_t<A>>;

  template <MemoryArray A, MemoryArray B>
  [[nodiscard]] bool have_same_mapping(A const &a, B const &b) noexcept {
    return a.data() == b.data() and a.shape() == b.shape() and a.indexmap().strides() == b.indexmap().strides();
  }

  // Classify two buffers assuming the destination does not overlap itself.
  template <MemoryArray A, MemoryArray B>
  [[nodiscard]] aliasing buffer_aliasing(A const &a, B const &b) noexcept {
    // Distinct owning arrays have disjoint storage.
    if constexpr (is_owning_array_v<A> and is_owning_array_v<B>) {
      if constexpr (std::is_same_v<A, B>) {
        if (&a == &b and a.size() != 0) return aliasing::in_place;
      }
      return aliasing::disjoint;
    }

    // A non-scalar element can contain an inline buffer with its own allocation ID.
    if constexpr (Scalar<get_value_t<A>> and Scalar<get_value_t<B>>) {
      auto const id_a = get_alloc_id(a);
      auto const id_b = get_alloc_id(b);
      if (id_a and id_b and id_a != id_b) return aliasing::disjoint;
    }

    if (a.size() == 0 or b.size() == 0) return aliasing::disjoint;
    if constexpr (have_same_rank_v<A, B> and have_same_value_type_v<A, B>) {
      if (have_same_mapping(a, b)) return aliasing::in_place;
    }
    return get_address_range(a).overlaps(get_address_range(b)) ? aliasing::may_overlap : aliasing::disjoint;
  }

  template <char OP, Array A>
  void visit_operands(expr_unary<OP, A> const &e, auto const &f) {
    f(e.a);
  }

  template <char OP, ArrayOrScalar L, ArrayOrScalar R>
  void visit_operands(expr<OP, L, R> const &e, auto const &f) {
    f(e.l, e.r);
  }

  template <typename F, Array... As>
  void visit_operands(expr_call<F, As...> const &e, auto const &f) {
    std::apply(f, e.a);
  }

  template <MemoryArray D, typename T>
  [[nodiscard]] aliasing aliasing_of(D const &dst, T const &src) noexcept {
    if constexpr (Scalar<T>) {
      return aliasing::disjoint;
    } else if constexpr (MemoryArray<T>) {
      return buffer_aliasing(dst, src);
    } else if constexpr (is_expression<T>) {
      auto result = aliasing::disjoint;
      auto check  = [&](auto const &operand) {
        result = result | aliasing_of(dst, operand);
        return result != aliasing::may_overlap;
      };
      // Stop at the first possible overlap.
      visit_operands(src, [&](auto const &...args) { return (check(args) and ...); });
      return result;
    } else {
      return aliasing::may_overlap;
    }
  }

} // namespace nda::mem::detail

namespace nda::mem {

  /**
   * @ingroup mem_utils
   * @brief Check whether an array, view or expression shares memory with the destination.
   *
   * @details For arithmetic and mapped expressions, only explicit operands are checked.
   * For arrays of arrays, only the outer buffers are compared.
   * Disjoint slices such as the even and odd elements of an array can give `may_overlap`.
   *
   * @param dst Destination array or view.
   * @param src Source array, view or expression.
   * @retval disjoint All operands are known to be disjoint from `dst`.
   * @retval in_place At least one operand overlaps `dst` and all overlapping operands have the same element mapping as `dst`.
   * @retval may_overlap An operand may overlap `dst` with a different element mapping.
   *
   * @pre The destination must not overlap itself.
   */
  template <MemoryArray D, Array A>
  [[nodiscard]] aliasing detect_aliasing(D const &dst, A const &src) {
    if (dst.size() == 0) return aliasing::disjoint;
    return detail::aliasing_of(dst, src);
  }

} // namespace nda::mem
