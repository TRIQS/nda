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
#include "../traits.hpp"

#include <functional>
#include <type_traits>

namespace nda::mem::detail {

  // Address range [begin, end) of a nonempty array or view.
  struct address_range {
    void const *begin, *end;

    [[nodiscard]] bool overlaps(address_range other) const { return std::less<>{}(begin, other.end) and std::less<>{}(other.begin, end); }
  };

  template <MemoryArray A>
  address_range get_address_range(A const &x) noexcept {
    long lo = 0, hi = 0;
    for (int i = 0; i < get_rank<A>; ++i) {
      auto ext = (x.shape()[i] - 1) * x.indexmap().strides()[i];
      (ext < 0 ? lo : hi) += ext;
    }
    return {x.data() + lo, x.data() + hi + 1};
  }

  // Return the allocation ID or nullptr if unknown.
  template <MemoryArray A>
  void const *get_alloc_id(A const &a) noexcept {
    if constexpr (requires { a.storage().alloc_id(); })
      return a.storage().alloc_id();
    else
      return nullptr;
  }

  template <MemoryArray A>
  inline constexpr bool is_owning_array_v = is_regular_v<A> and owns_storage_exclusively_v<typename A::storage_t> and Scalar<get_value_t<A>>;

  /// Check if the buffers of two arrays or views may overlap.
  template <MemoryArray A, MemoryArray B>
  [[nodiscard]] bool buffer_aliasing(A const &a, B const &b) {
    // Distinct owning arrays have disjoint storage.
    if constexpr (is_owning_array_v<A> and is_owning_array_v<B>) {
      if constexpr (std::is_same_v<A, B>) return &a == &b and a.size() != 0;
      return false;
    }

    auto id_a = get_alloc_id(a);
    auto id_b = get_alloc_id(b);
    if (id_a and id_b and id_a != id_b) return false;
    if (a.size() == 0 or b.size() == 0) return false;
    return get_address_range(a).overlaps(get_address_range(b));
  }

} // namespace nda::mem::detail
