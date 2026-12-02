// Copyright (c) 2026--present, The Simons Foundation
// This file is part of TRIQS/nda and is licensed under the Apache License, Version 2.0.
// SPDX-License-Identifier: Apache-2.0
// See LICENSE in the root of this distribution for details.

#include "./test_common.hpp"

#include <nda/nda.hpp>

#include <complex>
#include <concepts>
#include <cstdint>
#include <limits>
#include <random>

using namespace nda::rng;

namespace {

  using mt_rng = generator_adapter<std::mt19937_64>;

  template <typename A, typename B>
  constexpr bool interval_deducible = requires(A a, B b) { interval{a, b}; };

  template <typename A>
  constexpr bool fillable = requires(mt_rng &rng, A &a) { rng.fill(a, interval{0.0, 1.0}); };

  template <typename T, typename E>
  void check_range() {
    auto rng = generator_adapter{E{42}};
    auto a   = nda::array<T, 1>(600);
    if constexpr (nda::is_complex_v<T>) {
      rng.fill(a, interval{3.0, -2.0}, interval{1.5, 0.5});
      for (auto x : a) {
        EXPECT_TRUE(x.real() >= -2 and x.real() < 3);
        EXPECT_TRUE(x.imag() >= 0.5 and x.imag() < 1.5);
      }
    } else {
      rng.fill(a, interval{T(10), T(2)});
      EXPECT_GE(nda::min_element(a), T(2));
      if constexpr (std::integral<T>) {
        EXPECT_LE(nda::max_element(a), T(10));
      } else {
        EXPECT_LT(nda::max_element(a), T(10));
      }
    }
  }

  template <typename E>
  void check_all_types() {
    check_range<int, E>();
    check_range<unsigned, E>();
    check_range<long, E>();
    check_range<float, E>();
    check_range<double, E>();
    check_range<std::complex<float>, E>();
    check_range<std::complex<double>, E>();
  }

} // namespace

TEST(NDA, RandomTypesAndEngines) {
  check_all_types<std::mt19937_64>();
  check_all_types<std::mt19937>();     // 32 bits per call
  check_all_types<std::ranlux48>();    // 48 bits per call
  check_all_types<std::minstd_rand>(); // range not a power of two
}

TEST(NDA, RandomDefaults) {
  static_assert(std::same_as<decltype(interval{1, 2}), interval<int>>);
  static_assert(interval_deducible<double, double>);
  static_assert(not interval_deducible<int, double>);
  static_assert(std::same_as<uniform_distribution<>::result_type, double>);

  // the engine type is deduced from a seeded engine
  static_assert(std::same_as<decltype(generator_adapter{std::mt19937_64{}}), mt_rng>);
  static_assert(not std::constructible_from<mt_rng, std::uint64_t>);
  auto e       = std::mt19937_64{42};
  auto wrapped = generator_adapter{e};
  EXPECT_EQ(wrapped(), e());

  auto rng = generator_adapter{std::mt19937_64{42}};
  static_assert(std::same_as<decltype(rng.random()), double>);
  static_assert(std::same_as<decltype(rng.uniform()), double>);
  static_assert(std::same_as<decltype(rng.uniform(interval{1, 2})), double>);
  static_assert(std::same_as<decltype(rng.uniform_complex()), std::complex<double>>);
  static_assert(std::same_as<decltype(rng.uniform_complex<float>()), std::complex<float>>);

  // the default bounds are [0, 1), the real part is drawn first
  auto ref = generator_adapter{std::mt19937_64{42}};
  EXPECT_EQ(rng.uniform(), ref.random());
  auto const z = rng.uniform_complex();
  EXPECT_EQ(z.real(), ref.random());
  EXPECT_EQ(z.imag(), ref.random());

  // fill without bounds draws from [0, 1)
  auto v = nda::array<double, 1>(5);
  auto w = nda::array<double, 1>(5);
  generator_adapter{std::mt19937_64{1}}.fill(v);
  generator_adapter{std::mt19937_64{1}}.fill(w, interval{0.0, 1.0});
  EXPECT_EQ(v, w);
  auto vc = nda::array<std::complex<float>, 1>(5);
  auto wc = nda::array<std::complex<float>, 1>(5);
  generator_adapter{std::mt19937_64{1}}.fill(vc);
  generator_adapter{std::mt19937_64{1}}.fill(wc, interval{0.0f, 1.0f}, interval{0.0f, 1.0f});
  EXPECT_EQ(vc, wc);
}

TEST(NDA, RandomReproducible) {
  // the same values with every standard library, through every path
  auto const expected = nda::array<double, 1>{0x1.82a3befaddcbcp-1, 0x1.472f1f73724ap-1, 0x1.81192cfe1cbcfp-1, 0x1.171621fc50d68p-3};
  global_generator()  = generator_adapter{std::mt19937_64{42}};
  EXPECT_EQ(nda::rand<double>(4), expected);
  global_generator() = generator_adapter{std::mt19937_64{42}};
  auto const c       = nda::rand<std::complex<double>>(2);
  EXPECT_EQ(c(0), (std::complex<double>{expected(0), expected(1)}));
  EXPECT_EQ(c(1), (std::complex<double>{expected(2), expected(3)}));
  auto rng = generator_adapter{std::mt19937_64{42}};
  EXPECT_EQ(rng.random<double>(), expected(0));
  EXPECT_EQ(rng.uniform<double>(interval{-1.0, 1.0}), 2 * expected(1) - 1);
}

TEST(NDA, RandomEdgeCases) {
  auto rng = generator_adapter{std::mt19937_64{42}};
  EXPECT_EQ(rng.uniform<int>(interval{3, 3}), 3);
  EXPECT_EQ(rng.uniform<double>(interval{2.0, 2.0}), 2.0);
  auto const full = std::numeric_limits<std::uint64_t>::max();
  EXPECT_LE(rng.uniform<std::uint64_t>(interval{std::uint64_t{0}, full}), full);
  auto const coin = rng.random<int>();
  EXPECT_TRUE(coin == 0 or coin == 1);
  EXPECT_THROW((uniform_distribution<double>{interval{-1e308, 1e308}}), nda::runtime_error);
  EXPECT_THROW(rng.uniform_complex(interval{0.0, 1.0}, interval{-1e308, 1e308}), nda::runtime_error);
}

TEST(NDA, RandomFillWithDistribution) {
  auto a = nda::array<float, 1>(10);
  auto b = nda::array<float, 1>(10);
  generator_adapter{std::mt19937_64{1}}.fill<uniform_distribution>(a, interval{2, 10});
  generator_adapter{std::mt19937_64{1}}.fill(b, uniform_distribution<float>{interval{2, 10}});
  EXPECT_EQ(a, b);

  auto c = nda::array<std::complex<double>, 1>(10);
  auto d = nda::array<std::complex<double>, 1>(10);
  generator_adapter{std::mt19937_64{1}}.fill(c, interval{-1.0, 1.0}, interval{0.0, 2.0});
  auto rng = generator_adapter{std::mt19937_64{1}};
  for (auto &z : d) z = rng.uniform_complex(interval{-1.0, 1.0}, interval{0.0, 2.0});
  EXPECT_EQ(c, d);

  auto n = nda::array<double, 1>(1000);
  generator_adapter{std::mt19937_64{1}}.fill<std::normal_distribution>(n, 5.0, 0.1);
}

TEST(NDA, RandomFillVectorsAndViews) {
  // only 1-dimensional arrays and views are filled, arrays of higher rank through nda::flatten
  static_assert(fillable<nda::vector<double>>);
  static_assert(fillable<nda::array<double, 1>>);
  static_assert(not fillable<nda::matrix<double>>);
  static_assert(not fillable<nda::array<double, 3>>);
  auto A = nda::array<double, 3>(2, 3, 4);
  auto v = nda::array<double, 1>(24);
  generator_adapter{std::mt19937_64{3}}.fill(nda::flatten(A), interval{0.0, 1.0});
  generator_adapter{std::mt19937_64{3}}.fill(v, interval{0.0, 1.0});
  EXPECT_EQ(nda::flatten(A), v);

  // nda::rand draws in memory storage order: a Fortran-layout matrix holds the transpose of a C-layout one
  global_generator() = generator_adapter{std::mt19937_64{3}};
  auto C             = nda::matrix<double>::rand(4, 5);
  global_generator() = generator_adapter{std::mt19937_64{3}};
  auto F             = nda::matrix<double, nda::F_layout>::rand(5, 4);
  EXPECT_EQ(nda::transpose(C), F);

  // a temporary strided view is filled and the rest of the matrix is left alone
  auto m = nda::matrix<int>::zeros(5, 5);
  generator_adapter{std::mt19937_64{3}}.fill<uniform_distribution>(m(nda::range::all, 0), interval{1, 2});
  for (auto x : m(nda::range::all, 0)) EXPECT_TRUE(x == 1 or x == 2);
  m(nda::range::all, 0) = 0;
  EXPECT_EQ(m, nda::matrix<int>::zeros(5, 5));
}
