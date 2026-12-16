// Copyright (c) 2020--present, The Simons Foundation
// This file is part of TRIQS/nda and is licensed under the Apache License, Version 2.0.
// SPDX-License-Identifier: Apache-2.0
// See LICENSE in the root of this distribution for details.

#pragma once

#include "./bench_inputs.hpp"
#include <benchmark/benchmark.h>
#include <cstddef>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

namespace nda::bench {

  // Ops inherit these and override only what they do not support.
  struct op_defaults {
    static constexpr bool supports_complex = true;
    static constexpr bool supports_rank2   = true;
    static constexpr bool supports_rank3   = true;
    static constexpr bool supports_matrix  = true;
  };

  // Input ids leave out the value range, so two registrations can share a name; the tools select cases by name.
  inline void claim_case_name(std::string const &name) {
    static std::set<std::string> names;
    if (not names.insert(name).second) { throw std::logic_error("Duplicate benchmark name: " + name); }
  }

  // Runs one operation for one value type and an ordered list of input descriptors.
  //
  // Template parameters:
  //   ValueType: the element/scalar type shared by all inputs, e.g. double or std::complex<double>.
  //   Operation: a type providing static op(args...) and the supports_* flags, usually by inheriting
  //              op_defaults.
  //              An operation with a static target index instead provides op(output, args...).
  //   Inputs...: one descriptor per argument, in op's argument order, e.g. array_input<2>,
  //              scalar_input<>, matrix_input<>, or row_slice<matrix_input<>>.
  //
  // Registration and setup:
  //   register_case(name) checks the operation's supported types, ranks, and algebra, then registers
  //   a Google Benchmark case named <type>/<input ids>/<name> for the dimensions N = 16, 64, 256, 1024.
  //
  //   For each N, run_case receives benchmark::State and reads N from state.range(0).
  //   Each Input::create_input<ValueType>(N) creates and initializes its owned data, stored in
  //   input_data as a tuple of Input::input_type<ValueType>. array_input<2> creates an N x N array
  //   with random values in [1, 2) by default; scalar_input<> creates one random scalar and ignores N.
  //   A slice descriptor creates its underlying input's full allocation at this stage.
  //
  //   Input::get_benchmark_argument(data) exposes the argument passed to Operation::op: a reference
  //   for a full array/scalar, or a view for a slice. run_case calls it for each tuple element and
  //   passes the results to run. The owning input_data outlives these references and views.
  //   Both input creation and argument extraction happen once, before the timed iteration loop.
  //
  // Execution (run selects a path at compile time):
  //   - Operation::target present: copy that argument into an owning output once, then repeatedly
  //     call op(output, args...). All original arguments are still passed, including the target.
  //   - Array expression/view/reference returned: allocate and initialize an owning output once
  //     with the shape of op(args...), then evaluate output() = op(args...) each iteration.
  //   - Scalar or owning array returned: assign output = op(args...) each iteration; allocations
  //     performed inside op are therefore part of the measured work.
  //
  // Examples (op_add is the operation returning a + b):
  //   benchmark_runner<double, op_add, array_input<2>, scalar_input<>>
  //     owns an N x N double array and a double scalar, then times their addition into reused output.
  //   benchmark_runner<double, op_add, row_slice<matrix_input<>>, row_slice<matrix_input<>>>
  //     owns two N x N matrices and passes views of rows 0, 2, 4, ... to op_add.
  //   NDA_BENCHMARK(op_add, "add", types_double, array_input<2>, scalar_input<>)
  //     registers a runner for each value type in types_double (double and std::complex<double>).
  template <typename ValueType, typename Operation, typename... Inputs>
  struct benchmark_runner {
    static constexpr bool has_inputs = sizeof...(Inputs) > 0;
    static_assert(has_inputs, "A benchmark needs at least one input descriptor");

    template <typename Input>
    using argument_type = decltype(Input::get_benchmark_argument(std::declval<typename Input::template input_type<ValueType> &>()));

    // input_data owns the data; the arguments passed to the computation are references to it, or views of it for a slice.
    static void run_case(benchmark::State &state) {
      nda::rng::global_generator().seed(42);
      std::tuple<typename Inputs::template input_type<ValueType>...> input_data{Inputs::template create_input<ValueType>(state.range(0))...};
      std::apply([&state](auto &...data) { run(state, Inputs::get_benchmark_argument(data)...); }, input_data);
    }

    static void run(benchmark::State &state, auto const &...args) {
      if constexpr (requires { Operation::target; }) { // Tensor operations
        run_in_place(state, args...);
      } else {
        using ReturnType = decltype(Operation::op(args...));
        using ResultType = std::remove_cvref_t<ReturnType>;

        static constexpr bool reuse_output = nda::Array<ResultType> and (std::is_reference_v<ReturnType> or not nda::is_regular_v<ResultType>);

        if constexpr (reuse_output) {
          run_with_reused_output<ResultType>(state, args...);
        } else {
          run_with_returned_output<ResultType>(state, args...);
        }
      }
    }

    static void run_in_place(benchmark::State &state, auto const &...args) {
      // Copy the target once; repeated calls update the same output.
      auto const &target = std::get<Operation::target>(std::tie(args...));
      nda::get_regular_t<std::remove_cvref_t<decltype(target)>> output(target);
      for (auto s : state) {
        Operation::op(output, args...);
        benchmark::DoNotOptimize(output);
      }
    }

    template <typename ResultType>
    static void run_with_reused_output(benchmark::State &state, auto const &...args) {
      // The expression knows its shape. An eager subexpression, such as the matrix A * B in A * B + C, is evaluated for it.
      auto shape = Operation::op(args...).shape();
      nda::get_regular_t<ResultType> output(shape);
      output() = nda::get_value_t<ResultType>{}; // fault the pages in before the clock starts
      for (auto s : state) {
        output() = Operation::op(args...);
        benchmark::DoNotOptimize(output);
      }
    }

    template <typename ResultType>
    static void run_with_returned_output(benchmark::State &state, auto const &...args) {
      // ResultType also covers scalar reductions and eager array results.
      ResultType output{};
      for (auto s : state) {
        output = Operation::op(args...);
        benchmark::DoNotOptimize(output);
      }
    }

    template <typename Input>
    static constexpr bool supports_input() {
      using OperandType              = std::remove_cvref_t<argument_type<Input>>;
      constexpr bool value_supported = not nda::is_complex_v<ValueType> or Operation::supports_complex;

      if constexpr (nda::Array<OperandType>) {
        constexpr int rank               = nda::get_rank<OperandType>;
        constexpr bool rank2_supported   = rank != 2 or Operation::supports_rank2;
        constexpr bool rank3_supported   = rank != 3 or Operation::supports_rank3;
        constexpr bool algebra_supported = nda::get_algebra<OperandType> != 'M' or Operation::supports_matrix;
        return value_supported and rank2_supported and rank3_supported and algebra_supported;
      } else {
        return value_supported;
      }
    }

    // Name grammar <type>/<shape>/<op>, with the dimension appended by google-benchmark.
    static void register_case(std::string const &op_name) {
      constexpr bool inputs_supported = (supports_input<Inputs>() and ...);
      static_assert(inputs_supported, "Benchmark input type, rank, or algebra is unsupported by this operation");
      if constexpr (inputs_supported) {
        std::string shapes;
        ((shapes += (shapes.empty() ? "" : ",") + Inputs::id()), ...);
        auto name = std::string(type_tag<ValueType>()) + "/" + shapes + "/" + op_name;
        claim_case_name(name);
        benchmark::RegisterBenchmark(name, &benchmark_runner::run_case)
           ->RangeMultiplier(4)
           ->Range(16, 1024) // the dimension N along every axis: 16, 64, 256, 1024
           ->Unit(benchmark::kMicrosecond);
      }
    }
  };

  namespace detail {

    template <typename Operation, typename ValueTypes, typename... Inputs>
    struct input_registrar {
      using value_types_tuple = typename ValueTypes::tuple_type;

      input_registrar(std::string const &name) {
        [&]<std::size_t... I>(std::index_sequence<I...>) {
          (benchmark_runner<std::tuple_element_t<I, value_types_tuple>, Operation, Inputs...>::register_case(name), ...);
        }(std::make_index_sequence<std::tuple_size_v<value_types_tuple>>{});
      }
    };

  } // namespace detail
} // namespace nda::bench

// Arguments next to ## are not expanded first. JOIN expands __COUNTER__ to a number,
// then JOIN_IMPL pastes it into the unique registration variable name.
#define NDA_BENCH_JOIN_IMPL(A, B) A##B
#define NDA_BENCH_JOIN(A, B) NDA_BENCH_JOIN_IMPL(A, B)
// Keep the type list in __VA_ARGS__ so its template commas pass through intact.
#define NDA_BENCHMARK(OP_TYPE, NAME, ...)                                                                                                            \
  static ::nda::bench::detail::input_registrar<OP_TYPE, __VA_ARGS__> NDA_BENCH_JOIN(input_registrar_, __COUNTER__)(NAME);
