// Copyright (c) 2026--present, The Simons Foundation
// This file is part of TRIQS/nda and is licensed under the Apache License, Version 2.0.
// SPDX-License-Identifier: Apache-2.0
// See LICENSE in the root of this distribution for details.

/**
 * @file
 * @brief Provides a random number generator and a uniform distribution for nda arrays.
 */

#pragma once

#include "./concepts.hpp"
#include "./exceptions.hpp"
#include "./mem/address_space.hpp"
#include "./traits.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstdint>
#include <limits>
#include <random>
#include <type_traits>
#include <utility>

namespace nda::rng {

  /**
   * @addtogroup av_factories
   * @{
   */

  /**
   * @brief Check if a given type is a random number engine that produces 64 random bits per call.
   *
   * @tparam E Type to check.
   */
  template <typename E>
  concept Engine = std::uniform_random_bit_generator<E> and (E::min() == 0) and (E::max() == std::numeric_limits<std::uint64_t>::max());

  /**
   * @brief Interval between two values of the same type given in any order.
   *
   * @details The default ends are 0 and 1.
   *
   * @tparam T nda::Arithmetic type of the values.
   */
  template <Arithmetic T = double>
  struct interval {
    /// First end of the interval.
    T a = 0;

    /// Second end of the interval.
    T b = 1;

    /// Get the smaller end of the interval.
    [[nodiscard]] constexpr T min() const { return std::min(a, b); }

    /// Get the larger end of the interval.
    [[nodiscard]] constexpr T max() const { return std::max(a, b); }
  };

  // Class template argument deduction guide: both ends must have the same type.
  template <typename T>
  interval(T, T) -> interval<T>;

  namespace detail {

    template <typename T, Engine E>
    T canonical(E &e) {
      std::uint64_t const bits = e();
      if constexpr (std::same_as<T, double>) {
        return static_cast<double>(bits >> 11) * 0x1.0p-53;
      } else {
        return static_cast<float>(bits >> 40) * 0x1.0p-24f;
      }
    }

  } // namespace detail

  /**
   * @brief Check if a given type is a distribution that draws a value when called with an engine of type `E`.
   *
   * @tparam D Type to check.
   * @tparam E nda::rng::Engine type.
   */
  template <typename D, typename E>
  concept Distribution = Engine<E> and std::invocable<D &, E &>;

  /**
   * @brief Uniform distribution over an nda::rng::interval.
   *
   * @details Values are drawn from [interval::min(), interval::max()) for floating point types and from
   * [interval::min(), interval::max()] for integer types.
   *
   * @tparam T Integer type (except `bool`), `float` or `double`.
   */
  template <typename T = double>
  class uniform_distribution {
    static_assert((std::integral<T> and not std::same_as<T, bool>) or AnyOf<T, float, double>,
                  "Error in nda::rng::uniform_distribution: Unsupported value type (complex values are drawn from two intervals)");

    public:
    /// Type of the drawn values.
    using result_type = T;

    /// Default constructor draws from the interval [0, 1) ([0, 1] for integer types).
    uniform_distribution() = default;

    /**
     * @brief Construct a uniform distribution over an interval.
     *
     * @tparam U nda::Arithmetic type of the interval.
     * @param bounds Interval to draw from.
     * @throws nda::runtime_error If the width of a floating point interval is not finite.
     */
    template <typename U>
    explicit uniform_distribution(interval<U> const &bounds) : lo{static_cast<T>(bounds.min())}, hi{static_cast<T>(bounds.max())} {
      check_finite_width();
    }

    /**
     * @brief Draw a value.
     *
     * @tparam E nda::rng::Engine type.
     * @param e Engine.
     * @return Random value.
     */
    template <Engine E>
    result_type operator()(E &e) const {
      if constexpr (std::integral<T>) {
        auto const span = static_cast<std::uint64_t>(hi) - static_cast<std::uint64_t>(lo);
        // smallest 2^k - 1 >= span
        auto const mask = span == 0 ? std::uint64_t{0} : ~std::uint64_t{0} >> std::countl_zero(span);
        std::uint64_t r = 0;
        do { // NOLINT
          r = e() & mask;
        } while (r > span);
        return static_cast<T>(static_cast<std::uint64_t>(lo) + r);
      } else {
        auto const x = std::fma(hi - lo, detail::canonical<T>(e), lo);
        return x >= hi ? std::nextafter(hi, lo) : x;
      }
    }

    private:
    void check_finite_width() const {
      if constexpr (not std::integral<T>) {
        if (not std::isfinite(hi - lo))
          NDA_RUNTIME_ERROR << "Error in nda::rng::uniform_distribution: The width of the interval [" << lo << ", " << hi << ") is not finite";
      }
    }

    T lo = 0;
    T hi = 1;
  };

  /**
   * @brief Adapter that owns an engine and draws values and arrays from it.
   *
   * @details Engines with fewer than 64 bits per call, e.g. `std::mt19937`, are wrapped in
   * `std::independent_bits_engine<E, 64, std::uint64_t>`. The generator itself satisfies nda::rng::Engine.
   *
   * @tparam E Engine type satisfying `std::uniform_random_bit_generator`.
   */
  template <std::uniform_random_bit_generator E>
  class generator_adapter {
    using engine64_t = std::conditional_t<Engine<E>, E, std::independent_bits_engine<E, 64, std::uint64_t>>;

    public:
    /// Type of the engine.
    using engine_type = E;

    /// Type of the random bits returned by operator()().
    using result_type = std::uint64_t;

    /// Get the smallest value returned by operator()().
    static constexpr result_type min() { return 0; }

    /// Get the largest value returned by operator()().
    static constexpr result_type max() { return std::numeric_limits<result_type>::max(); }

    /// Default constructor uses a default seeded engine.
    generator_adapter() = default; //NOLINT

    /**
     * @brief Construct a generator from a seeded engine.
     * @param e Engine.
     */
    explicit generator_adapter(E e) : engine(std::move(e)) {}

    /**
     * @brief Draw 64 random bits.
     * @return Random 64-bit unsigned integer.
     */
    result_type operator()() { return engine(); }

    /**
     * @brief Draw a value from a distribution.
     *
     * @tparam D nda::rng::Distribution type.
     * @param dist Distribution.
     * @return Random value.
     */
    template <Distribution<engine64_t> D>
    auto operator()(D &&dist) { // NOLINT (dist is called as an lvalue, not forwarded)
      return dist(engine);
    }

    /**
     * @brief Draw a value from the default nda::rng::uniform_distribution, i.e. from [0, 1).
     *
     * @tparam T Integer or floating point value type.
     * @return Random value.
     */
    template <typename T = double>
    T random() {
      return uniform_distribution<T>{}(engine);
    }

    /**
     * @brief Draw a value from an interval (see nda::rng::uniform_distribution).
     *
     * @tparam T Integer or floating point value type.
     * @tparam U nda::Arithmetic type of the interval.
     * @param bounds Interval to draw from.
     * @return Random value.
     * @throws nda::runtime_error If the width of a floating point interval is not finite.
     */
    template <typename T = double, typename U = T>
    T uniform(interval<U> const &bounds = {}) {
      return uniform_distribution<T>{bounds}(engine);
    }

    /**
     * @brief Draw a complex value with the real and the imaginary part from an interval each.
     *
     * @details Both parts are drawn from [interval::min(), interval::max()), the real part first.
     *
     * @tparam T Real type of the complex value, `float` or `double`.
     * @tparam U nda::Arithmetic type of the intervals.
     * @param re Interval of the real part.
     * @param im Interval of the imaginary part.
     * @return Random complex value.
     * @throws nda::runtime_error If the width of one of the intervals is not finite.
     */
    template <typename T = double, typename U = T>
    std::complex<T> uniform_complex(interval<U> const &re = {}, interval<U> const &im = {}) {
      return make_uniform_complex<T>(re, im)(engine);
    }

    /**
     * @brief Fill a 1-dimensional array or view with values drawn from a distribution.
     *
     * @details The elements are filled in index order. Contiguous arrays of higher rank can be filled through
     * nda::flatten. A distribution passed as an lvalue keeps its state.
     *
     * @tparam A nda::MemoryArrayOfRank<1> type in host-accessible memory.
     * @tparam D nda::rng::Distribution type.
     * @param a Array or view to fill.
     * @param dist Distribution.
     */
    template <MemoryArrayOfRank<1> A, Distribution<engine64_t> D>
    void fill(A &&a, D &&dist) { // NOLINT (a is written and dist is called as an lvalue: neither is forwarded)
      static_assert(mem::have_host_compatible_addr_space<std::remove_cvref_t<A>>,
                    "Error in nda::rng::generator_adapter::fill: The array must be in host-accessible memory");
      for (long i = 0; i < a.size(); ++i) a(i) = dist(engine);
    }

    /**
     * @brief Fill a 1-dimensional array or view with values drawn from the distribution `Dist<get_value_t<A>>(args...)`.
     *
     * @details For example, `rng.fill<uniform_distribution>(a, interval{2, 10})`.
     *
     * @tparam Dist Distribution class template with the value type as its template parameter.
     * @tparam A nda::MemoryArrayOfRank<1> type in host-accessible memory.
     * @tparam Args Types of the distribution's constructor arguments.
     * @param a Array or view to fill.
     * @param args Constructor arguments of the distribution.
     */
    template <template <typename> class Dist, MemoryArrayOfRank<1> A, typename... Args>
    void fill(A &&a, Args &&...args) { // NOLINT (a is written, not forwarded)
      using dist_t = Dist<get_value_t<A>>;
      static_assert(std::constructible_from<dist_t, Args...>,
                    "Error in nda::rng::generator_adapter::fill: The distribution cannot be made from the arguments");
      fill(a, dist_t(std::forward<Args>(args)...));
    }

    /**
     * @brief Fill a 1-dimensional array or view with values drawn from the interval [0, 1).
     *
     * @details For complex arrays, both parts are drawn from [0, 1), the real part first.
     *
     * @tparam A nda::MemoryArrayOfRank<1> type in host-accessible memory.
     * @param a Array or view to fill.
     */
    template <MemoryArrayOfRank<1> A>
    void fill(A &&a) { // NOLINT (a is written, not forwarded)
      using real_t = remove_complex_t<get_value_t<A>>;
      if constexpr (is_complex_v<get_value_t<A>>) {
        fill(a, interval<real_t>{}, interval<real_t>{});
      } else {
        fill(a, interval<real_t>{});
      }
    }

    /**
     * @brief Fill a 1-dimensional real array or view with values drawn from an interval (see
     * nda::rng::uniform_distribution).
     *
     * @tparam A nda::MemoryArrayOfRank<1> type in host-accessible memory.
     * @tparam U nda::Arithmetic type of the interval.
     * @param a Array or view to fill.
     * @param bounds Interval to draw from.
     * @throws nda::runtime_error If the width of a floating point interval is not finite.
     */
    template <MemoryArrayOfRank<1> A, typename U>
    void fill(A &&a, interval<U> const &bounds) { // NOLINT (a is written, not forwarded)
      static_assert(not is_complex_v<get_value_t<A>>, "Error in nda::rng::generator_adapter::fill: Use two intervals for complex arrays");
      fill(a, uniform_distribution<get_value_t<A>>{bounds});
    }

    /**
     * @brief Fill a 1-dimensional complex array or view with values whose real and imaginary parts are drawn from an
     * interval each (see nda::rng::generator_adapter::uniform_complex).
     *
     * @tparam A nda::MemoryArrayOfRank<1> type in host-accessible memory.
     * @tparam U nda::Arithmetic type of the intervals.
     * @param a Array or view to fill.
     * @param re Interval of the real part.
     * @param im Interval of the imaginary part.
     * @throws nda::runtime_error If the width of one of the intervals is not finite.
     */
    template <MemoryArrayOfRank<1> A, typename U>
    void fill(A &&a, interval<U> const &re, interval<U> const &im) { // NOLINT (a is written, not forwarded)
      static_assert(is_complex_v<get_value_t<A>>, "Error in nda::rng::generator_adapter::fill: Use one interval for real arrays");
      fill(a, make_uniform_complex<remove_complex_t<get_value_t<A>>>(re, im));
    }

    private:
    template <typename T, typename U>
    static auto make_uniform_complex(interval<U> const &re, interval<U> const &im) {
      static_assert(AnyOf<T, float, double>, "Error in nda::rng::generator_adapter::uniform_complex: The real type must be float or double");
      auto const re_dist = uniform_distribution<T>{re};
      auto const im_dist = uniform_distribution<T>{im};
      return [re_dist, im_dist](auto &e) { return std::complex<T>{re_dist(e), im_dist(e)}; };
    }

    engine64_t engine;
  };

  /**
   * @brief Get the global random number generator used by nda::rand.
   *
   * @note The global generator is not thread-safe.
   *
   * @return Reference to the global generator.
   */
  inline generator_adapter<std::mt19937_64> &global_generator() {
    static generator_adapter<std::mt19937_64> rng{};
    return rng;
  }

  /** @} */

} // namespace nda::rng
