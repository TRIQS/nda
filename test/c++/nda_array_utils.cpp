// Copyright (c) 2024--present, The Simons Foundation
// This file is part of TRIQS/nda and is licensed under the Apache License, Version 2.0.
// SPDX-License-Identifier: Apache-2.0
// See LICENSE in the root of this distribution for details.

#include "./test_common.hpp"

#include <nda/nda.hpp>

#include <iostream>

// Test fixture for testing various array utilities.
struct NDAArrayUtilities : public ::testing::Test {
  protected:
  NDAArrayUtilities() {
    nda::rng::global_generator().fill(nda::flatten(A_d), nda::rng::interval{-0.5, 0.5});
    M_l = nda::matrix<long>::ones(mat_shape);
    V_c = nda::vector<std::complex<double>>::rand(vec_shape);
  }

  std::array<long, 3> arr_shape{2, 3, 4};
  nda::array<double, 3> A_d{arr_shape};
  std::array<long, 2> mat_shape{3, 5};
  nda::matrix<long> M_l;
  std::array<long, 1> vec_shape{2};
  nda::vector<std::complex<double>> V_c;
};

TEST_F(NDAArrayUtilities, FirstDimAndSecondDim) {
  EXPECT_EQ(nda::first_dim(A_d), arr_shape[0]);
  EXPECT_EQ(nda::second_dim(A_d), arr_shape[1]);
  EXPECT_EQ(nda::first_dim(M_l), mat_shape[0]);
  EXPECT_EQ(nda::second_dim(M_l), mat_shape[1]);
  EXPECT_EQ(nda::first_dim(V_c), vec_shape[0]);
}

TEST_F(NDAArrayUtilities, StreamOperator) {
  // array types
  std::cout << A_d << std::endl;
  std::cout << M_l << std::endl;
  std::cout << V_c << std::endl;

  // view types
  std::cout << A_d(0, nda::ellipsis{}) << std::endl;

  // binary expressions
  std::cout << V_c + V_c << std::endl;

  // function call expression
  std::cout << nda::cos(A_d) << std::endl;

  // unary expressions
  std::cout << -V_c << std::endl;
}

TEST_F(NDAArrayUtilities, EqualToOperator) {
  auto B_d = A_d;
  EXPECT_TRUE(A_d == B_d);
  EXPECT_FALSE(A_d != B_d);

  B_d(0, 0, 0) += 1.0;
  EXPECT_FALSE(A_d == B_d);
  EXPECT_TRUE(A_d != B_d);

  std::vector<int> vec{1, 2, 3};
  nda::vector<int> V_i(nda::vector_view<int>{vec});
  EXPECT_TRUE(V_i == vec);
  EXPECT_TRUE(vec == V_i);
  EXPECT_FALSE(V_i != vec);
  EXPECT_FALSE(vec != V_i);

  vec[1] = 4;
  EXPECT_FALSE(V_i == vec);
  EXPECT_FALSE(vec == V_i);
  EXPECT_TRUE(V_i != vec);
  EXPECT_TRUE(vec != V_i);
}
