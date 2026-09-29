// Copyright (c) 2024--present, The Simons Foundation
// This file is part of TRIQS/nda and is licensed under the Apache License, Version 2.0.
// SPDX-License-Identifier: Apache-2.0
// See LICENSE in the root of this distribution for details.

/**
 * @file
 * @brief Provides a lazy expression for advanced (NumPy-style) array indexing.
 */

#pragma once

#include "./concepts.hpp"
#include "./exceptions.hpp"
#include "./layout/bound_check_worker.hpp"
#include "./layout/for_each.hpp"
#include "./layout/range.hpp"
#include "./layout/slice_static.hpp"
#include "./macros.hpp"
#include "./mem/address_space.hpp"
#include "./mem/policies.hpp"
#include "./stdutil/array.hpp"
#include "./traits.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <iterator>
#include <ranges>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace nda {

  namespace detail {

    // Number of arguments that are index containers.
    template <typename... Args>
    constexpr size_t n_idx_containers = (size_t{0} + ... + static_cast<size_t>(IndexContainer<Args>));

    // Position of the argument that applies to dimension n when calling an object of rank Rank with Args.
    // An ellipsis covers Rank - sizeof...(Args) + 1 dimensions.
    template <int Rank, typename... Args>
    constexpr int arg_pos(int n) {
      constexpr int e_pos = slice_static::ellipsis_position<Args...>();
      constexpr int e_len = Rank - static_cast<int>(sizeof...(Args)) + 1;
      return slice_static::q_of_n(n, e_pos, e_len);
    }

    // Dimension that each dimension n becomes after calling an object of rank Rank with Args, or -1 if a long argument
    // removes it.
    template <int Rank, typename... Args>
    constexpr std::array<int, Rank> new_dim_of_n() {
      constexpr std::array<bool, sizeof...(Args)> is_long = {IndexType<Args>...};
      auto result                                         = std::array<int, Rank>{};
      for (int n = 0, p = 0; n < Rank; ++n) result[n] = is_long[arg_pos<Rank, Args...>(n)] ? -1 : p++;
      return result;
    }

    // Dimensions of the view obtained by calling an object of rank Rank with Args that are indexed by an IndexContainer.
    template <int Rank, typename... Args>
    constexpr auto indexed_dims_of() {
      constexpr std::array<bool, sizeof...(Args)> is_container = {IndexContainer<Args>...};
      constexpr auto new_dim                                   = new_dim_of_n<Rank, Args...>();
      auto result                                              = std::array<int, n_idx_containers<Args...>>{};
      for (int n = 0, c = 0; n < Rank; ++n)
        if (is_container[arg_pos<Rank, Args...>(n)]) result[c++] = new_dim[n];
      return result;
    }

    // Do the arguments access an element or slice an object of rank Rank: ranges, range::all, ellipsis or longs?
    template <int Rank, typename... Args>
    constexpr bool is_call_or_slice = ((is_range_or_ellipsis<Args> or IndexType<Args>) and ...)
       and (sizeof...(Args) == Rank or (ellipsis_is_present<Args...> and sizeof...(Args) <= Rank + 1));

    // Replace index containers with range::all for view construction.
    template <typename Arg>
    auto make_view_arg_for_indexed(Arg const &arg) {
      if constexpr (IndexContainer<Arg>) {
        return range::all;
      } else {
        return arg;
      }
    }

    // Convert the index containers among the arguments to an array of index lists (std::vector<long>).
    template <typename... Args>
    auto make_idx_lists(Args const &...args) {
      auto result = std::array<std::vector<long>, n_idx_containers<Args...>>{};
      size_t i    = 0;
      auto append = [&]<typename Arg>(Arg const &arg) {
        if constexpr (IndexContainer<Arg>) result[i++] = std::vector<long>(std::ranges::begin(arg), std::ranges::end(arg));
      };
      (append(args), ...);
      return result;
    }

    // Half-open address range spanned by the elements of a memory array.
    template <MemoryArray A>
    std::pair<void const *, void const *> address_range(A const &x) {
      long lo = 0, hi = 0;
      for (int i = 0; i < get_rank<A>; ++i) {
        auto ext = (x.shape()[i] - 1) * x.indexmap().strides()[i];
        (ext < 0 ? lo : hi) += ext;
      }
      return {x.data() + lo, x.data() + hi + 1};
    }

    // Do the elements of two memory arrays share memory?
    template <MemoryArray A, MemoryArray B>
    bool overlap(A const &x, B const &y) {
      if (x.size() == 0 or y.size() == 0) return false;
      auto const [x0, x1] = address_range(x);
      auto const [y0, y1] = address_range(y);
      auto const lt       = std::less<void const *>{};
      return lt(x0, y1) and lt(y0, x1);
    }

    // Does a view type keep its data alive, i.e. does it have the nda::shared owning policy?
    template <typename A>
    constexpr bool is_shared_view = requires { requires std::same_as<typename A::owning_policy_t, shared>; };

  } // namespace detail

  /**
   * @addtogroup av_utils
   * @{
   */

  /// Constexpr variable that is true if type `T` is an nda::expr_indexed.
  template <typename T>
  inline constexpr bool is_expr_indexed_v = false;

  /**
   * @brief Lazy expression for advanced array indexing with arbitrary index containers.
   *
   * @details This expression type enables NumPy-style advanced indexing where arrays can be
   * indexed with containers of arbitrary integers (e.g., `std::vector<long>`). Unlike regular
   * slicing which returns a view, advanced indexing returns a lazy expression because the
   * selected elements may not be contiguous in memory.
   *
   * The expression stores:
   * - The source array with any range-based slicing already applied. For lvalue arrays and for views this is a
   *   borrowed view. For rvalue arrays with heap storage it is a view with an nda::shared owning policy that takes over
   *   the memory of the temporary (no copy). Only for rvalue arrays with other storage (e.g. stack or SSO) it is a copy
   *   of the sliced array.
   * - One index list (`std::vector<long>`) per indexed dimension, copied from the index containers
   *
   * An array, a view or an nda::expr_indexed on the right hand side of an assignment that shares memory with the
   * assigned elements, e.g. `A = A(perm)` or `A(idx1) = A(idx2)`, is evaluated into a temporary array first. Other lazy
   * expressions are not checked for aliasing. A temporary expression that owns a copy of the data cannot be sliced and a
   * temporary expression over a view with shared ownership returns elements by value, since a reference would refer to
   * the temporary.
   *
   * Example usage:
   * @code{.cpp}
   * nda::array<double, 2> arr(10, 20);
   * std::vector<long> indices = {3, 7, 1};
   * auto expr = arr(indices, nda::range::all);  // Returns expr_indexed
   * nda::array<double, 2> result = expr;        // Materializes the expression
   * @endcode
   *
   * @tparam A Type of the internal array: a `basic_array_view` with a borrowed or shared owning policy, or a
   * `basic_array` if the source was an rvalue with non-heap storage.
   * @tparam IndexedDims `std::array<int, N>` with the dimensions of the array indexed by the containers.
   */
  template <typename A, auto IndexedDims>
  struct expr_indexed {
    /// Number of index lists.
    static constexpr size_t n_idx_lists = IndexedDims.size();
    static_assert(n_idx_lists > 0, "expr_indexed requires at least one index container");
    static_assert(mem::on_host<A>, "expr_indexed only supports arrays in the Host address space");

    /// Internal array/view of the source data.
    A a;

    /// Index lists, one per indexed dimension.
    std::array<std::vector<long>, n_idx_lists> idx_lists;

    /// Dimensions of the array indexed by the index lists.
    static constexpr std::array<int, n_idx_lists> indexed_dims = IndexedDims;

    /// Rank of the expression (same as underlying array).
    static constexpr int rank = get_rank<A>;

    /// Value type of the underlying array.
    using value_type = typename A::value_type;

    /**
     * @brief Construct from an array/view and the index lists.
     *
     * @details If `NDA_ENFORCE_BOUNDCHECK` is defined, the indices are checked against the extents of the array/view.
     *
     * @param a Array/view of the source data.
     * @param idx_lists Index lists, one per indexed dimension.
     */
    expr_indexed(A a, std::array<std::vector<long>, n_idx_lists> idx_lists) : a(std::move(a)), idx_lists(std::move(idx_lists)) {
#ifdef NDA_ENFORCE_BOUNDCHECK
      for (size_t c = 0; c < n_idx_lists; ++c) {
        auto len = this->a.shape()[indexed_dims[c]];
        for (auto i : this->idx_lists[c]) assert_in_bounds(1, &len, i);
      }
#endif
    }

    // Copy and move construction rebind the expression, assignment (see below) writes through to the elements, like
    // for nda::basic_array_view.

    /// Default copy constructor.
    expr_indexed(expr_indexed const &) = default;

    /// Default move constructor.
    expr_indexed(expr_indexed &&) = default;

    private:
    // Position of the index list for dimension d, or -1 if there is none.
    static constexpr int idx_list_of_dim(int d) {
      for (size_t c = 0; c < n_idx_lists; ++c)
        if (indexed_dims[c] == d) return static_cast<int>(c);
      return -1;
    }

    // Is dimension d indexed by an index list?
    static constexpr bool has_idx_list(int d) { return idx_list_of_dim(d) >= 0; }

    // Map an index along dimension D through its index list, if any.
    template <int D>
    [[nodiscard]] long resolve_index(long i) const {
      if constexpr (not has_idx_list(D)) {
        return i;
      } else {
        auto const &lst = idx_lists[idx_list_of_dim(D)];
#ifdef NDA_ENFORCE_BOUNDCHECK
        auto len = std::ssize(lst);
        assert_in_bounds(1, &len, i);
#endif
        return lst[i];
      }
    }

    // Restrict an index list to a range, range::all (and an ellipsis) leaves it unchanged.
    static std::vector<long> slice_idx_list(std::vector<long> const &lst, range const &rg) {
      auto len = std::ssize(lst);
#ifdef NDA_ENFORCE_BOUNDCHECK
      assert_in_bounds(1, &len, rg);
#endif
      auto const rg_res = slice_static::resolve_range(rg, len);
      auto result       = std::vector<long>{};
      result.reserve(rg_res.size());
      for (auto i : rg_res) result.push_back(lst[i]);
      return result;
    }
    static std::vector<long> slice_idx_list(std::vector<long> const &lst, range::all_t) { return lst; }

    // Index lists that survive a call with Args (i.e. not consumed by a long argument): their positions in idx_lists
    // and the dimensions they index in the sliced array.
    template <typename... Args>
    struct remaining_idx_lists {
      static constexpr auto new_dim = detail::new_dim_of_n<rank, Args...>();
      static constexpr size_t size  = std::ranges::count_if(indexed_dims, [](int d) { return new_dim[d] >= 0; });
      static constexpr auto pos     = [] {
        auto result = std::array<int, size>{};
        for (size_t c = 0, k = 0; c < n_idx_lists; ++c)
          if (new_dim[indexed_dims[c]] >= 0) result[k++] = static_cast<int>(c);
        return result;
      }();
      static constexpr auto dims = [] {
        auto result = std::array<int, size>{};
        for (size_t k = 0; k < size; ++k) result[k] = new_dim[indexed_dims[pos[k]]];
        return result;
      }();
    };

    // Argument passed to the array for dimension D in a block-wise assignment: a long on indexed dimensions, range::all
    // otherwise.
    template <int D>
    using block_arg_t = std::conditional_t<has_idx_list(D), long, range::all_t>;

    // Can RHS be called with the arguments of a block-wise assignment?
    template <typename RHS>
    static constexpr bool can_assign_blocks = []<size_t... Ds>(std::index_sequence<Ds...>) {
      return requires(RHS const &rhs, block_arg_t<static_cast<int>(Ds)> const &...args) { rhs(args...); };
    }(std::make_index_sequence<rank>{});

    // Assign block-wise? Blocks of an expr_indexed right hand side that still carry index lists would copy the lists for
    // every block, so such right hand sides are assigned element by element.
    template <typename RHS>
    static constexpr bool assign_blocks = [] {
      if constexpr (can_assign_blocks<RHS>) {
        return not[]<size_t... Ds>(std::index_sequence<Ds...>) {
          return is_expr_indexed_v<decltype(std::declval<RHS const &>()(std::declval<block_arg_t<static_cast<int>(Ds)> const &>()...))>;
        }
        (std::make_index_sequence<rank>{});
      } else {
        return false;
      }
    }();

    // Call f once per combination of positions in the index lists with one argument per dimension: the position on
    // indexed dimensions and range::all otherwise. Calling the expression or a same-shaped array with these arguments
    // yields the block of the remaining dimensions.
    template <typename F>
    void for_each_block(F &&f) const {
      auto idx_shape = std::array<long, n_idx_lists>{};
      for (size_t c = 0; c < n_idx_lists; ++c) idx_shape[c] = std::ssize(idx_lists[c]);
      nda::for_each(idx_shape, [&f](auto... is) {
        auto is_tuple  = std::tie(is...);
        auto block_arg = [&is_tuple]<int D>() -> block_arg_t<D> {
          if constexpr (has_idx_list(D)) {
            return std::get<idx_list_of_dim(D)>(is_tuple);
          } else {
            return range::all;
          }
        };
        [&]<size_t... Ds>(std::index_sequence<Ds...>) {
          f(block_arg.template operator()<static_cast<int>(Ds)>()...);
        }(std::make_index_sequence<rank>{});
      });
    }

    // Element access and slicing implementation, see operator() for the semantics. With CopyElement, an element is
    // returned by value instead of by reference.
    template <bool CopyElement = false, typename Self, typename... Args>
    [[nodiscard]] static decltype(auto) slice_impl(Self &self, Args const &...args) {
      auto args_tuple = std::tie(args...);

      // Argument passed on to the array for dimension D: a long resolves through the index list (if any) and removes
      // the dimension, an ellipsis becomes range::all, a range on an indexed dimension is applied to the index list
      // instead (below) and everything else is forwarded.
      auto array_arg = [&]<int D, typename Arg>(Arg const &arg) {
        if constexpr (IndexType<Arg>) {
          return self.template resolve_index<D>(arg);
        } else if constexpr (has_idx_list(D) or std::same_as<Arg, ellipsis>) {
          return range::all;
        } else {
          return arg;
        }
      };
      decltype(auto) sliced = [&]<size_t... Ds>(std::index_sequence<Ds...>) -> decltype(auto) {
        return self.a(array_arg.template operator()<static_cast<int>(Ds)>(std::get<detail::arg_pos<rank, Args...>(Ds)>(args_tuple))...);
      }(std::make_index_sequence<rank>{});

      using remaining = remaining_idx_lists<Args...>;
      if constexpr (remaining::size == 0) {
        if constexpr (CopyElement and std::is_lvalue_reference_v<decltype(sliced)>)
          return std::remove_cvref_t<decltype(sliced)>{sliced};
        else
          return sliced;
      } else {
        // slice the index list at position C with the argument of its dimension
        auto sliced_idx_list = [&]<int C>() {
          return slice_idx_list(self.idx_lists[C], std::get<detail::arg_pos<rank, Args...>(indexed_dims[C])>(args_tuple));
        };
        return [&]<size_t... Ks>(std::index_sequence<Ks...>) {
          return expr_indexed<decltype(sliced), remaining::dims>{std::move(sliced), {sliced_idx_list.template operator()<remaining::pos[Ks]>()...}};
        }(std::make_index_sequence<remaining::size>{});
      }
    }

    public:
    /**
     * @brief Get the shape of the expression.
     * @return `std::array<long, rank>` specifying the shape.
     */
    [[nodiscard]] std::array<long, rank> shape() const {
      auto result = a.shape();
      for (size_t c = 0; c < n_idx_lists; ++c) result[indexed_dims[c]] = std::ssize(idx_lists[c]);
      return result;
    }

    /**
     * @brief Get the total size of the expression.
     * @return Number of elements.
     */
    [[nodiscard]] long size() const { return stdutil::product(shape()); }

    /**
     * @brief Check if the expression reads from the memory of a given array/view.
     *
     * @tparam B nda::MemoryArray type.
     * @param x Array/view to check against.
     * @return True if the underlying array/view and `x` share memory.
     */
    template <MemoryArray B>
    [[nodiscard]] bool overlaps(B const &x) const {
      return detail::overlap(a, x);
    }

    /**
     * @brief Copy assignment operator assigns the elements of the right hand side to the indexed elements.
     * @param rhs Source expression to assign from.
     * @return Reference to this expression.
     */
    expr_indexed &operator=(expr_indexed const &rhs) { return operator= <expr_indexed>(rhs); }

    /**
     * @brief Assignment operator from an array or expression.
     *
     * @details The assignment loops over the indexed dimensions only and assigns the block of the remaining dimensions
     * as a view, so that the optimized copy of nda::basic_array_view is used. If the right hand side cannot be sliced
     * with `long` and `range::all` arguments, the assignment is done element by element. If it is an array, a view or
     * an nda::expr_indexed that shares memory with the assigned elements, it is evaluated into a temporary array first.
     * If `NDA_ENFORCE_BOUNDCHECK` is defined, the shapes are checked.
     *
     * @tparam RHS Type satisfying ArrayOfRank<rank>.
     * @param rhs Source array/expression to assign from.
     * @return Reference to this expression.
     */
    template <ArrayOfRank<rank> RHS>
    expr_indexed &operator=(RHS const &rhs) {
#ifdef NDA_ENFORCE_BOUNDCHECK
      if (shape() != rhs.shape())
        NDA_RUNTIME_ERROR << "Error in nda::expr_indexed::operator=: Shape mismatch:\n LHS.shape() = " << shape()
                          << "\n RHS.shape() = " << rhs.shape();
#endif
      if constexpr (MemoryArray<RHS>) {
        if (detail::overlap(a, rhs)) return *this = typename RHS::regular_type{rhs};
      } else if constexpr (is_expr_indexed_v<RHS>) {
        if (rhs.overlaps(a)) return *this = make_regular(rhs);
      }
      auto assign = [this, &rhs](auto const &...args) { (*this)(args...) = rhs(args...); };
      if constexpr (assign_blocks<RHS>) {
        for_each_block(assign);
      } else {
        nda::for_each(shape(), assign);
      }
      return *this;
    }

    /**
     * @brief Assignment operator from a scalar value.
     *
     * @details The behavior depends on the algebra of the expression:
     * - 'A' (array) and 'V' (vector): The scalar is assigned to all elements.
     * - 'M' (matrix): The scalar is assigned to the diagonal of the expression and all other elements are set to zero.
     *
     * @tparam RHS Scalar type.
     * @param rhs Scalar value.
     * @return Reference to this expression.
     */
    template <typename RHS>
      requires(is_scalar_for_v<RHS, expr_indexed>)
    expr_indexed &operator=(RHS const &rhs) {
      if constexpr (get_algebra<A> == 'M') {
        static_assert(rank == 2, "Error in nda::expr_indexed: Matrix algebra requires rank 2");
        if constexpr (is_scalar_or_convertible_v<RHS>)
          for_each_block([this](auto const &...args) { (*this)(args...) = 0; });
        else
          for_each_block([this, &rhs](auto const &...args) { (*this)(args...) = RHS{0 * rhs}; });
        auto const sh = shape();
        for (long i = 0; i < std::min(sh[0], sh[1]); ++i) (*this)(i, i) = rhs;
      } else {
        for_each_block([this, &rhs](auto const &...args) { (*this)(args...) = rhs; });
      }
      return *this;
    }

    /**
     * @brief Function call operator for element access and slicing.
     *
     * @details Takes the same arguments as an nda::basic_array_view: `range`, `range::all`, `ellipsis` and `long`.
     * A `long` removes the dimension; on an indexed dimension the index is first mapped through the index list, which
     * is then dropped. Ranges on an indexed dimension select a subset of the index list, on other dimensions they are
     * forwarded to the underlying array.
     *
     * @tparam Args Argument types.
     * @param args Indices or slicing arguments.
     * @return A new expr_indexed with the remaining index lists, or the sliced view or element reference if no
     * index list remains. A temporary expression over a view with shared ownership returns an element by value, since
     * a reference would refer to the temporary.
     */
    template <typename... Args>
      requires(detail::is_call_or_slice<rank, Args...>)
    [[nodiscard]] decltype(auto) operator()(Args const &...args) & {
      return slice_impl(*this, args...);
    }

    /// Const overload.
    template <typename... Args>
      requires(detail::is_call_or_slice<rank, Args...>)
    [[nodiscard]] decltype(auto) operator()(Args const &...args) const & {
      return slice_impl(*this, args...);
    }

    /// Rvalue overload for expressions over a view.
    template <typename... Args>
      requires(detail::is_call_or_slice<rank, Args...> and not is_regular_v<A>)
    [[nodiscard]] decltype(auto) operator()(Args const &...args) && {
      return slice_impl<detail::is_shared_view<A>>(*this, args...);
    }

    /// Const rvalue overload for expressions over a view.
    template <typename... Args>
      requires(detail::is_call_or_slice<rank, Args...> and not is_regular_v<A>)
    [[nodiscard]] decltype(auto) operator()(Args const &...args) const && {
      return slice_impl<detail::is_shared_view<A>>(*this, args...);
    }

    /// Deleted for temporary expressions that own their data, since the result would refer to the temporary.
    template <typename... Args>
      requires(detail::is_call_or_slice<rank, Args...> and is_regular_v<A>)
    void operator()(Args const &...args) && = delete;

    /// Deleted for temporary expressions that own their data, since the result would refer to the temporary.
    template <typename... Args>
      requires(detail::is_call_or_slice<rank, Args...> and is_regular_v<A>)
    void operator()(Args const &...args) const && = delete;

    /**
     * @brief Subscript operator for rank-1 expressions.
     *
     * @details Forwards the argument to the function call operator.
     *
     * @tparam T Argument type.
     * @param x Index or slicing argument.
     * @return Result of the corresponding function call.
     */
    template <typename T>
    [[nodiscard]] decltype(auto) operator[](T const &x) & {
      static_assert(rank == 1, "Error in nda::expr_indexed: Subscript operator is only available for rank 1 expressions");
      return (*this)(x);
    }

    /// Const overload.
    template <typename T>
    [[nodiscard]] decltype(auto) operator[](T const &x) const & {
      static_assert(rank == 1, "Error in nda::expr_indexed: Subscript operator is only available for rank 1 expressions");
      return (*this)(x);
    }

    /// Rvalue overload for expressions over a view.
    template <typename T>
      requires(not is_regular_v<A>)
    [[nodiscard]] decltype(auto) operator[](T const &x) && {
      static_assert(rank == 1, "Error in nda::expr_indexed: Subscript operator is only available for rank 1 expressions");
      return std::move(*this)(x);
    }

    /// Const rvalue overload for expressions over a view.
    template <typename T>
      requires(not is_regular_v<A>)
    [[nodiscard]] decltype(auto) operator[](T const &x) const && {
      static_assert(rank == 1, "Error in nda::expr_indexed: Subscript operator is only available for rank 1 expressions");
      return std::move(*this)(x);
    }

    /// Deleted for temporary expressions that own their data, since the result would refer to the temporary.
    template <typename T>
      requires(is_regular_v<A>)
    void operator[](T const &x) && = delete;

    /// Deleted for temporary expressions that own their data, since the result would refer to the temporary.
    template <typename T>
      requires(is_regular_v<A>)
    void operator[](T const &x) const && = delete;
  };

  /// Specialization of nda::is_expr_indexed_v for nda::expr_indexed types.
  template <typename A, auto IndexedDims>
  inline constexpr bool is_expr_indexed_v<expr_indexed<A, IndexedDims>> = true;

  /**
   * @brief Get the algebra of an expr_indexed (inherits from the underlying array).
   * @tparam A Array type.
   * @tparam IndexedDims Indexed dimensions.
   */
  template <typename A, auto IndexedDims>
  inline constexpr char get_algebra<expr_indexed<A, IndexedDims>> = get_algebra<A>;

  /// Specialization of nda::is_expression for nda::expr_indexed types.
  template <typename A, auto IndexedDims>
  inline constexpr bool is_expression<expr_indexed<A, IndexedDims>> = true;

  /** @} */

  namespace mem {

    /// Specialization of nda::mem::get_addr_space for nda::expr_indexed types.
    template <typename A, auto IndexedDims>
    static constexpr AddressSpace get_addr_space<expr_indexed<A, IndexedDims>> = get_addr_space<A>;

  } // namespace mem

} // namespace nda
