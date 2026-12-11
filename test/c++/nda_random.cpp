// Copyright (c) 2026--present, The Simons Foundation
// This file is part of TRIQS/nda and is licensed under the Apache License, Version 2.0.
// SPDX-License-Identifier: Apache-2.0
// See LICENSE in the root of this distribution for details.

#include "./test_common.hpp"

#include <nda/nda.hpp>

#include <array>
#include <complex>
#include <concepts>
#include <cstdint>
#include <limits>
#include <random>
#include <thread>

using namespace nda::rng;

namespace {

  using mt_rng = generator_adapter<std::mt19937_64>;

  template <typename A>
  constexpr bool fillable = requires(mt_rng &rng, A &a) { rng.fill(a, interval{0.0, 1.0}); };

  template <typename A, typename D>
  constexpr bool fillable_from = requires(mt_rng &rng, A &a, D &d) { rng.fill(a, d); };

  template <typename T, typename E>
  void check_range() {
    auto rng = generator_adapter{E{42}};
    auto a   = nda::array<T, 1>(600);
    if constexpr (nda::is_complex_v<T>) {
      rng.fill(a, {3.0, -2.0}, {1.5, 0.5});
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
    check_range<long double, E>();
    check_range<std::complex<float>, E>();
    check_range<std::complex<double>, E>();
    check_range<std::complex<long double>, E>();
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
  static_assert(std::same_as<decltype(interval{}), interval<double>>);

  // an interval is made from both ends or none
  static_assert(not std::constructible_from<interval<double>, double>);
  static_assert(not std::constructible_from<uniform_distribution<double>, interval<int>>);
  static_assert(std::same_as<uniform_distribution<>::result_type, double>);

  // the engine type is deduced from a seeded engine
  static_assert(std::same_as<decltype(generator_adapter{std::mt19937_64{}}), mt_rng>);
  static_assert(not std::constructible_from<mt_rng, std::uint64_t>);
  auto e       = std::mt19937_64{42};
  auto wrapped = generator_adapter{e};
  EXPECT_EQ(wrapped(), e());

  auto rng = generator_adapter{std::mt19937_64{42}};
  static_assert(std::same_as<decltype(rng.random()), double>);
  static_assert(std::same_as<decltype(rng.uniform(interval{1, 2})), int>);
  static_assert(std::same_as<decltype(rng.uniform<int>({1, 2})), int>);
  static_assert(std::same_as<decltype(rng.random_complex()), std::complex<double>>);
  static_assert(std::same_as<decltype(rng.random_complex<float>()), std::complex<float>>);
  static_assert(std::same_as<decltype(rng.uniform_complex(interval{0.f, 1.f}, interval{0.f, 1.f})), std::complex<float>>);
  static_assert(std::same_as<decltype(rng.uniform_complex<double>({0.0, 1.0}, {0.0, 1.0})), std::complex<double>>);

  // the default bounds are [0, 1), the real part is drawn first
  auto ref = generator_adapter{std::mt19937_64{42}};
  EXPECT_EQ(rng.uniform(interval{0.0, 1.0}), ref.random());
  auto const z = rng.random_complex();
  EXPECT_EQ(z.real(), ref.random());
  EXPECT_EQ(z.imag(), ref.random());
  EXPECT_EQ(rng.uniform_complex(interval{0.0, 1.0}, interval{0.0, 1.0}), ref.random_complex());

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

  // float draws use the upper 24 bits of the same engine output
  global_generator().seed(42);
  EXPECT_EQ(nda::rand<float>(1)(0), 0x1.82a3bep-1f);
}

TEST(NDA, RandomRandWithIntervals) {
  // nda::rand with intervals is the same as filling the flattened array from the global generator
  auto const shape = std::array<long, 2>{3, 4};
  auto exp_d       = nda::array<double, 2>(shape);
  auto exp_c       = nda::matrix<std::complex<float>, nda::F_layout>(shape);
  global_generator().seed(5);
  global_generator().fill(nda::flatten(exp_d), interval{-2.0, 3.0});
  global_generator().fill(nda::flatten(exp_c), interval{-1.f, 1.f}, interval{0.f, 2.f});

  global_generator().seed(5);
  EXPECT_EQ((nda::array<double, 2>::rand(shape, {-2.0, 3.0})), exp_d);
  EXPECT_EQ((nda::matrix<std::complex<float>, nda::F_layout>::rand(shape, {-1.f, 1.f}, {0.f, 2.f})), exp_c);

  global_generator().seed(5);
  EXPECT_EQ(nda::rand(shape, interval{-2.0, 3.0}), exp_d);
  static_assert(std::same_as<decltype(nda::rand<float>(shape, {0.f, 1.f})), nda::array<float, 2>>);
  auto const c = nda::rand<std::complex<double>>(shape, {-1.0, 1.0}, {0.0, 2.0});
  for (auto z : c) {
    EXPECT_TRUE(z.real() >= -1 and z.real() < 1);
    EXPECT_TRUE(z.imag() >= 0 and z.imag() < 2);
  }
}

TEST(NDA, RandomGlobalGeneratorIsThreadLocal) {
  // a thread starts from the default seeded engine, whatever the seed of the thread that created it
  global_generator().seed(42);
  auto unseeded = std::uint64_t{0};
  std::thread([&] { unseeded = global_generator()(); }).join();
  EXPECT_EQ(unseeded, std::mt19937_64{}());
  EXPECT_EQ(global_generator()(), std::mt19937_64{42}());

  // a seed sequence of a common seed and the thread index gives each thread its own values
  auto draws = std::array<std::uint64_t, 2>{};
  for (auto k : {0, 1}) {
    auto seq = std::seed_seq{42, k};
    std::thread([&] {
      global_generator().seed(seq);
      draws[k] = global_generator()();
    }).join();
    EXPECT_EQ(draws[k], std::mt19937_64{seq}());
  }
  EXPECT_NE(draws[0], draws[1]);
}

TEST(NDA, RandomSeedAndEngine) {
  // seeding is the same as adapting a seeded engine, also for wrapped engines
  auto rng = mt_rng{};
  rng.seed(42);
  EXPECT_EQ(rng(), std::mt19937_64{42}());
  auto rng32 = generator_adapter<std::mt19937>{};
  rng32.seed(7);
  EXPECT_EQ(rng32(), generator_adapter{std::mt19937{7}}());
  auto seq = std::seed_seq{1, 2, 3};
  rng.seed(seq);
  EXPECT_EQ(rng(), std::mt19937_64{seq}());

  // the state of the engine can be saved and restored
  static_assert(std::same_as<mt_rng::engine_t, std::mt19937_64>);
  static_assert(std::same_as<decltype(rng.engine()), std::mt19937_64 &>);
  static_assert(std::same_as<decltype(rng32.engine()), std::independent_bits_engine<std::mt19937, 64, std::uint64_t> &>);
  static_assert(std::same_as<decltype(rng32.engine()), decltype(rng32)::engine_t &>);
  auto const state = rng.engine();
  auto const x     = rng.random();
  rng.engine()     = state;
  EXPECT_EQ(rng.random(), x);
}

TEST(NDA, RandomLongDouble) {
  auto const a = nda::rand<long double>(100);
  EXPECT_GE(nda::min_element(a), 0.0L);
  EXPECT_LT(nda::max_element(a), 1.0L);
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
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(rng.uniform(interval{nan, 1.0}), nda::runtime_error);
  EXPECT_THROW(rng.uniform(interval{1.0, nan}), nda::runtime_error);
}

TEST(NDA, RandomFillWithDistribution) {
  auto a = nda::array<float, 1>(10);
  auto b = nda::array<float, 1>(10);
  generator_adapter{std::mt19937_64{1}}.fill<uniform_distribution>(a, interval{2.f, 10.f});
  generator_adapter{std::mt19937_64{1}}.fill(b, uniform_distribution<float>{interval{2.f, 10.f}});
  EXPECT_EQ(a, b);

  auto c = nda::array<std::complex<double>, 1>(10);
  auto d = nda::array<std::complex<double>, 1>(10);
  generator_adapter{std::mt19937_64{1}}.fill(c, interval{-1.0, 1.0}, interval{0.0, 2.0});
  auto rng = generator_adapter{std::mt19937_64{1}};
  for (auto &z : d) z = rng.uniform_complex(interval{-1.0, 1.0}, interval{0.0, 2.0});
  EXPECT_EQ(c, d);

  auto n = nda::array<double, 1>(1000);
  generator_adapter{std::mt19937_64{1}}.fill<std::normal_distribution>(n, 5.0, 0.1);

  // the distribution has to draw values of the value type of the array
  static_assert(fillable_from<nda::array<double, 1>, uniform_distribution<double>>);
  static_assert(fillable_from<nda::array<double, 1>, std::normal_distribution<double>>);
  static_assert(not fillable_from<nda::array<float, 1>, uniform_distribution<double>>);
  static_assert(not fillable_from<nda::array<int, 1>, uniform_distribution<double>>);
  static_assert(not fillable_from<nda::array<std::complex<double>, 1>, uniform_distribution<double>>);
}

TEST(NDA, RandomFillVectorsAndViews) {
  // only 1-dimensional arrays and views are filled, arrays of higher rank through nda::flatten
  static_assert(fillable<nda::vector<double>>);
  static_assert(fillable<nda::array<double, 1>>);
  static_assert(not fillable<nda::matrix<double>>);
  static_assert(not fillable<nda::array<double, 3>>);

#ifdef NDA_HAVE_CUDA
  // only arrays in host-accessible memory are filled
  static_assert(not fillable<nda::cuvector<double>>);
  static_assert(not fillable_from<nda::cuvector<double>, uniform_distribution<double>>);
#endif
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
