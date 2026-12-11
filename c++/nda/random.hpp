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
   * @addtogroup av_random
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
   * @details Either both ends are given or none, in which case they are 0 and 1.
   *
   * @tparam T Integer or floating point type of the values.
   */
  template <typename T = double>
  struct interval {
    static_assert(std::is_arithmetic_v<T>, "Error in nda::rng::interval: The ends must have an integer or floating point type");

    /// First end of the interval.
    T a = 0;

    /// Second end of the interval.
    T b = 1;

    /// Default constructor makes the interval with the ends 0 and 1.
    constexpr interval() = default;

    /**
     * @brief Construct an interval from its two ends.
     *
     * @param a First end of the interval.
     * @param b Second end of the interval.
     */
    constexpr interval(T a, T b) : a{a}, b{b} {}

    /// Get the smaller end of the interval.
    [[nodiscard]] constexpr T min() const { return std::min(a, b); }

    /// Get the larger end of the interval.
    [[nodiscard]] constexpr T max() const { return std::max(a, b); }
  };

  namespace detail {

    // Uniform value in [0, 1) from the upper 1 <= N <= 64 bits of one engine call.
    template <typename T, int N, Engine E>
    T upper_bits(E &e) {
      constexpr T scale = T(0.5) / static_cast<T>(std::uint64_t{1} << (N - 1)); // 2^-N
      return static_cast<T>(e() >> (64 - N)) * scale;
    }

    // Uniform value in [0, 1) with all mantissa bits random: a second engine call provides the bits beyond 64.
    template <typename T, Engine E>
    T canonical(E &e) {
      constexpr int digits = std::numeric_limits<T>::digits;
      static_assert(digits <= 128, "Error in nda::rng::detail::canonical: Floating point types with more than 128 digits are not supported");
      if constexpr (digits <= 64) {
        return upper_bits<T, digits>(e);
      } else {
        auto const hi = upper_bits<T, 64>(e);
        return hi + upper_bits<T, digits - 64>(e) * T(0x1p-64);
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
   * [interval::min(), interval::max()] for integer types. The same engine state gives the same `float`, `double` and
   * integer values on every platform, while `long double` values depend on its platform specific precision: all its
   * mantissa bits are random, which takes two engine calls per value if it has more than 64 (and at most 128) of them.
   *
   * @tparam T Integer type (except `bool`) or floating point type.
   */
  template <typename T = double>
  class uniform_distribution {
    static_assert((std::integral<T> and not std::same_as<T, bool>) or std::floating_point<T>,
                  "Error in nda::rng::uniform_distribution: Unsupported value type (complex values are drawn from two intervals)");

    public:
    /// Type of the drawn values.
    using result_type = T;

    /// Default constructor draws from the interval [0, 1) ([0, 1] for integer types).
    uniform_distribution() = default;

    /**
     * @brief Construct a uniform distribution over an interval.
     *
     * @param bounds Interval to draw from.
     * @throws nda::runtime_error If the width of a floating point interval is not finite, e.g. if one of its ends is NaN.
     */
    explicit uniform_distribution(interval<T> const &bounds) : lo{bounds.min()}, hi{bounds.max()} {
      if constexpr (not std::integral<T>) {
        if (not std::isfinite(bounds.b - bounds.a))
          NDA_RUNTIME_ERROR << "Error in nda::rng::uniform_distribution: The width of the interval with the ends " << bounds.a << " and " << bounds.b
                            << " is not finite";
      }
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
        // upper bits of the engine call, as few as can hold span (at least one)
        auto const shift = std::countl_zero(span | 1);
        std::uint64_t r  = 0;
        do { // NOLINT
          r = e() >> shift;
        } while (r > span);
        return static_cast<T>(static_cast<std::uint64_t>(lo) + r);
      } else {
        auto const x = std::fma(hi - lo, detail::canonical<T>(e), lo);
        return x >= hi ? std::nextafter(hi, lo) : x;
      }
    }

    private:
    T lo = 0;
    T hi = 1;
  };

  /**
   * @brief Adapter that owns an engine and draws values and arrays from it.
   *
   * @details An engine that satisfies nda::rng::Engine, e.g. `std::mt19937_64`, is used as it is. Any other engine, e.g.
   * `std::mt19937`, has to be a copyable and seedable random number engine and is wrapped in
   * `std::independent_bits_engine<BaseEngine, 64, std::uint64_t>` to get 64 random bits per call. The generator itself
   * satisfies nda::rng::Engine.
   *
   * @tparam BaseEngine Type of the engine the generator is built on.
   */
  template <std::uniform_random_bit_generator BaseEngine>
    requires Engine<BaseEngine> or (std::copyable<BaseEngine> and requires(BaseEngine &e) { e.seed(); })
  class generator_adapter {
    public:
    /// Type of the 64-bit engine that is drawn from and returned by engine(): `BaseEngine` or
    /// `std::independent_bits_engine<BaseEngine, 64, std::uint64_t>`.
    using engine_t = std::conditional_t<Engine<BaseEngine>, BaseEngine, std::independent_bits_engine<BaseEngine, 64, std::uint64_t>>;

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
    explicit generator_adapter(BaseEngine e) : eng(std::move(e)) {}

    /**
     * @brief Reseed the engine by calling its `seed` member function.
     *
     * @details For example, `nda::rng::global_generator().seed(42)`.
     *
     * @tparam Args Types of the seed arguments.
     * @param args Arguments forwarded to the `seed` member function of the engine.
     */
    template <typename... Args>
    void seed(Args &&...args) {
      eng.seed(std::forward<Args>(args)...);
    }

    /**
     * @brief Get the engine, e.g. to save and restore its state.
     * @return Reference to the engine, wrapped in `std::independent_bits_engine` if it has fewer than 64 bits per call.
     */
    [[nodiscard]] engine_t &engine() { return eng; }

    /// Const overload of generator_adapter::engine().
    [[nodiscard]] engine_t const &engine() const { return eng; }

    /**
     * @brief Draw 64 random bits.
     * @return Random 64-bit unsigned integer.
     */
    result_type operator()() { return eng(); }

    /**
     * @brief Draw a value from a distribution.
     *
     * @tparam D nda::rng::Distribution type.
     * @param dist Distribution.
     * @return Random value.
     */
    template <Distribution<engine_t> D>
    auto operator()(D &&dist) { // NOLINT (dist is called as an lvalue, not forwarded)
      return dist(eng);
    }

    /**
     * @brief Draw a value from the default nda::rng::uniform_distribution, i.e. from [0, 1) for floating point types and
     * from [0, 1] for integer types.
     *
     * @tparam T Integer or floating point value type.
     * @return Random value.
     */
    template <typename T = double>
    T random() {
      return uniform_distribution<T>{}(eng);
    }

    /**
     * @brief Draw a complex value with the real and the imaginary part from [0, 1) each, the real part first.
     *
     * @tparam T Real type of the complex value, a floating point type.
     * @return Random complex value.
     */
    template <typename T = double>
    std::complex<T> random_complex() {
      return uniform_complex<T>({}, {});
    }

    /**
     * @brief Draw a value from an interval (see nda::rng::uniform_distribution).
     *
     * @details The value type is deduced from the interval, so a braced list needs an explicit type, e.g.
     * `rng.uniform(interval{1, 5})` or `rng.uniform<int>({1, 5})`.
     *
     * @tparam T Integer or floating point type of the interval and of the value.
     * @param bounds Interval to draw from.
     * @return Random value.
     * @throws nda::runtime_error If the width of a floating point interval is not finite.
     */
    template <typename T>
    T uniform(interval<T> const &bounds) {
      return uniform_distribution<T>{bounds}(eng);
    }

    /**
     * @brief Draw a complex value with the real and the imaginary part from an interval each.
     *
     * @details Both parts are drawn from [interval::min(), interval::max()), the real part first. The real type is deduced
     * from the intervals, so braced lists need an explicit type, e.g. `rng.uniform_complex<double>({-1.0, 1.0}, {0.0, 2.0})`.
     *
     * @tparam T Type of the intervals and real type of the complex value, a floating point type.
     * @param re Interval of the real part.
     * @param im Interval of the imaginary part.
     * @return Random complex value.
     * @throws nda::runtime_error If the width of one of the intervals is not finite.
     */
    template <typename T>
    std::complex<T> uniform_complex(interval<T> const &re, interval<T> const &im) {
      return make_uniform_complex<T>(re, im)(eng);
    }

    /**
     * @brief Fill a 1-dimensional array or view with values drawn from a distribution.
     *
     * @details The elements are filled in index order. Contiguous arrays of higher rank can be filled through
     * nda::flatten. A distribution passed as an lvalue keeps its state.
     *
     * @tparam A nda::MemoryArrayOfRank<1> type in host-accessible memory.
     * @tparam D nda::rng::Distribution type that draws values of the value type of the array.
     * @param a Array or view to fill.
     * @param dist Distribution.
     */
    template <MemoryArrayOfRank<1> A, Distribution<engine_t> D>
      requires mem::have_host_compatible_addr_space<A> and std::same_as<std::invoke_result_t<D &, engine_t &>, get_value_t<A>>
    void fill(A &&a, D &&dist) { // NOLINT (a is written and dist is called as an lvalue: neither is forwarded)
      for (long i = 0; i < a.size(); ++i) a(i) = dist(eng);
    }

    /**
     * @brief Fill a 1-dimensional array or view with values drawn from the distribution `Dist<get_value_t<A>>(args...)`.
     *
     * @details For example, `rng.fill<uniform_distribution>(a, interval{2.0, 10.0})` for an array `a` of `double` values. The
     * arguments have to match the value type of the array.
     *
     * @tparam Dist Distribution class template with the value type as its template parameter.
     * @tparam A nda::MemoryArrayOfRank<1> type in host-accessible memory.
     * @tparam Args Types of the distribution's constructor arguments.
     * @param a Array or view to fill.
     * @param args Constructor arguments of the distribution.
     */
    template <template <typename> class Dist, MemoryArrayOfRank<1> A, typename... Args>
      requires mem::have_host_compatible_addr_space<A>
    void fill(A &&a, Args &&...args) { // NOLINT (a is written, not forwarded)
      using dist_t = Dist<get_value_t<A>>;
      static_assert(std::constructible_from<dist_t, Args...>,
                    "Error in nda::rng::generator_adapter::fill: The distribution cannot be made from the arguments");
      fill(a, dist_t(std::forward<Args>(args)...));
    }

    /**
     * @brief Fill a 1-dimensional array or view with values drawn from the default nda::rng::uniform_distribution.
     *
     * @details The values are drawn from [0, 1) for floating point types and from [0, 1] for integer types. For complex
     * arrays, both parts are drawn from [0, 1), the real part first.
     *
     * @tparam A nda::MemoryArrayOfRank<1> type in host-accessible memory.
     * @param a Array or view to fill.
     */
    template <MemoryArrayOfRank<1> A>
      requires mem::have_host_compatible_addr_space<A>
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
     * @param a Array or view to fill.
     * @param bounds Interval to draw from, of the value type of the array.
     * @throws nda::runtime_error If the width of a floating point interval is not finite.
     */
    template <MemoryArrayOfRank<1> A>
      requires mem::have_host_compatible_addr_space<A>
    void fill(A &&a, interval<remove_complex_t<get_value_t<A>>> const &bounds) { // NOLINT (a is written, not forwarded)
      static_assert(not is_complex_v<get_value_t<A>>, "Error in nda::rng::generator_adapter::fill: Use two intervals for complex arrays");
      fill(a, uniform_distribution<get_value_t<A>>{bounds});
    }

    /**
     * @brief Fill a 1-dimensional complex array or view with values whose real and imaginary parts are drawn from an
     * interval each (see nda::rng::generator_adapter::uniform_complex).
     *
     * @tparam A nda::MemoryArrayOfRank<1> type in host-accessible memory.
     * @param a Array or view to fill.
     * @param re Interval of the real part, of the real type of the array.
     * @param im Interval of the imaginary part, of the real type of the array.
     * @throws nda::runtime_error If the width of one of the intervals is not finite.
     */
    template <MemoryArrayOfRank<1> A>
      requires mem::have_host_compatible_addr_space<A>
    void fill(A &&a, interval<remove_complex_t<get_value_t<A>>> const &re, // NOLINT (a is written, not forwarded)
              interval<remove_complex_t<get_value_t<A>>> const &im) {
      static_assert(is_complex_v<get_value_t<A>>, "Error in nda::rng::generator_adapter::fill: Use one interval for real arrays");
      fill(a, make_uniform_complex<remove_complex_t<get_value_t<A>>>(re, im));
    }

    private:
    template <typename T>
    static auto make_uniform_complex(interval<T> const &re, interval<T> const &im) {
      static_assert(std::floating_point<T>, "Error in nda::rng::generator_adapter::uniform_complex: The real type must be a floating point type");
      auto const re_dist = uniform_distribution<T>{re};
      auto const im_dist = uniform_distribution<T>{im};
      return [re_dist, im_dist](auto &e) { return std::complex<T>{re_dist(e), im_dist(e)}; };
    }

    engine_t eng;
  };

  /**
   * @brief Get the global random number generator used by nda::rand.
   *
   * @note The generator is thread-local. Every thread starts from the same default seed, so that threads draw the same
   * values unless each of them is seeded differently.
   *
   * @return Reference to the global generator.
   */
  inline generator_adapter<std::mt19937_64> &global_generator() {
    thread_local generator_adapter<std::mt19937_64> rng{};
    return rng;
  }

  /** @} */

} // namespace nda::rng
