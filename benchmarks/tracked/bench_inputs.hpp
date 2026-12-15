// Copyright (c) 2020--present, The Simons Foundation
// This file is part of TRIQS/nda and is licensed under the Apache License, Version 2.0.
// SPDX-License-Identifier: Apache-2.0
// See LICENSE in the root of this distribution for details.

#pragma once

#include <nda/nda.hpp>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <tuple>

namespace nda::bench {
  // Explicit value types for one registration; every operand uses the same type.
  template <typename... Ts>
  struct types {
    template <typename T>
    static constexpr std::size_t count = (std::size_t{0} + ... + std::size_t{std::same_as<T, Ts>});

    static constexpr bool supported = (nda::is_any_of<Ts, float, double, std::complex<float>, std::complex<double>> and ...);
    static constexpr bool unique = ((count<Ts> == 1) and ...);

    static_assert(sizeof...(Ts) > 0, "Select at least one benchmark value type");
    static_assert(supported, "Supported benchmark types: float, double, std::complex<float>, std::complex<double>");
    static_assert(unique, "Benchmark value types must not contain duplicates");

    using tuple_type = std::tuple<Ts...>;
  };

  // Tag used in the benchmark name. The Python tools read it back from the case names: give a new
  // tag its C++ type in VALUE_TYPES in tools/benchmarks/common.py too, or the report's groupings
  // and the charts' legend show the bare tag.
  template <typename ValueType>
  consteval std::string_view type_tag() {
    if constexpr (std::same_as<ValueType, float>) {
      return "f32";
    } else if constexpr (std::same_as<ValueType, double>) {
      return "f64";
    } else if constexpr (std::same_as<ValueType, std::complex<float>>) {
      return "c64";
    } else if constexpr (std::same_as<ValueType, std::complex<double>>) {
      return "c128";
    } else {
      return "Unknown";
    }
  }

  // Tag used in the benchmark name; the Python tools shorten "_C_layout" away in titles.
  template <typename Layout>
  consteval std::string_view layout_tag() {
    if constexpr (std::same_as<Layout, nda::C_layout>) {
      return "C_layout";
    } else if constexpr (std::same_as<Layout, nda::F_layout>) {
      return "F_layout";
    } else if constexpr (std::same_as<Layout, nda::C_stride_layout>) {
      return "C_stride_layout";
    } else if constexpr (std::same_as<Layout, nda::F_stride_layout>) {
      return "F_stride_layout";
    } else {
      return "Unknown";
    }
  }

  // Inputs are drawn from nda::rng::global_generator(). Real values come from [Lower, Upper); complex values take their
  // real part from [Lower, Upper) and their imaginary part from [0, Upper - Lower).
  template <typename ValueType, auto Lower, auto Upper>
  auto real_interval() {
    using real_t = nda::remove_complex_t<ValueType>;
    return nda::rng::interval<real_t>{static_cast<real_t>(Lower), static_cast<real_t>(Upper)};
  }

  template <typename ValueType, auto Lower, auto Upper>
  auto imag_interval() {
    using real_t = nda::remove_complex_t<ValueType>;
    return nda::rng::interval<real_t>{real_t{0}, static_cast<real_t>(Upper - Lower)};
  }

  // The default [1, 2) keeps inputs away from zero for division, log, and sqrt.
  template <std::int32_t Rank, char Algebra = 'A', typename Layout = nda::C_layout, auto Lower = 1.0, auto Upper = 2.0>
  struct array_input {
    static constexpr bool is_matrix     = Algebra == 'M' and Rank == 2;
    static constexpr bool is_array      = Algebra == 'A';
    static constexpr bool is_vector     = Algebra == 'V' and Rank == 1;

    static_assert(Rank > 0, "Input rank must be positive");
    static_assert(is_array or is_matrix or is_vector, "Input must be an array ('A'), a rank-2 matrix ('M'), or a rank-1 vector ('V')");
    static_assert(nda::is_any_of<Layout, nda::C_layout, nda::F_layout, nda::C_stride_layout, nda::F_stride_layout>,
                  "Input layout must be one of the four named layout policies");

    static constexpr std::string_view name = is_matrix ? "M" : is_vector ? "V" : "A";

    template <typename ValueType>
    using input_type = nda::basic_array<ValueType, Rank, Layout, Algebra, nda::heap<>>;

    static std::string id() {
      return std::string(name) + std::to_string(Rank) + "_" + std::string(layout_tag<Layout>());
    }

    static std::int64_t input_size(std::int64_t N) {
      return static_cast<std::int64_t>(std::pow(N, Rank));
    }

    template <typename ValueType>
    static auto create_input(std::int64_t N) {
      using ArrayType = input_type<ValueType>;
      auto shape = nda::stdutil::make_initialized_array<Rank>(N);
      if constexpr (nda::is_complex_v<ValueType>) {
        return ArrayType::rand(shape, real_interval<ValueType, Lower, Upper>(), imag_interval<ValueType, Lower, Upper>());
      } else {
        return ArrayType::rand(shape, real_interval<ValueType, Lower, Upper>());
      }
    }

    template <typename InputDataType>
    static auto &get_benchmark_argument(InputDataType &input_data) {
      return input_data;
    }
  };



  template <auto Lower = 1.0, auto Upper = 2.0>
  struct scalar_input {
    template <typename ValueType>
    using input_type = ValueType;

    static std::string id() {
      return "S";
    }

    static constexpr std::int64_t input_size(std::int64_t) {
      return 0;
    }

    template <typename ValueType>
    static ValueType create_input(std::int64_t) {
      auto &gen = nda::rng::global_generator();
      if constexpr (nda::is_complex_v<ValueType>) {
        return gen.uniform_complex(real_interval<ValueType, Lower, Upper>(), imag_interval<ValueType, Lower, Upper>());
      } else {
        return gen.uniform(real_interval<ValueType, Lower, Upper>());
      }
    }

    template <typename InputDataType>
    static auto &get_benchmark_argument(InputDataType &input_data) {
      return input_data;
    }
  };

  // Every Step-th row of a rank-2 input, as a strided view of the data that the input owns.
  template <typename Input, std::int64_t Step = 2>
  struct row_slice {
    static_assert(Step > 0, "Slice step must be positive");

    template <typename ValueType>
    using input_type = typename Input::template input_type<ValueType>;

    static std::int64_t input_size(std::int64_t N) {
      return Input::input_size(N);
    }

    template <typename ValueType>
    static auto create_input(std::int64_t N) {
      return Input::template create_input<ValueType>(N);
    }

    static std::string id() {
      return Input::id() + ".slice(axis=0,start=0,step=" + std::to_string(Step) + ")";
    }

    template <typename InputDataType>
    static auto get_benchmark_argument(InputDataType &input_data) {
      auto &a = Input::get_benchmark_argument(input_data);
      return a(nda::range(0, a.extent(0), Step), nda::range::all);
    }
  };

  template <typename Layout = nda::C_layout, auto Lower = 1.0, auto Upper = 2.0>
  using matrix_input = array_input<2, 'M', Layout, Lower, Upper>;

  template <typename Layout = nda::C_layout, auto Lower = 1.0, auto Upper = 2.0>
  using vector_input = array_input<1, 'V', Layout, Lower, Upper>;

  using types_double = types<double, std::complex<double>>;

} // namespace nda::bench
