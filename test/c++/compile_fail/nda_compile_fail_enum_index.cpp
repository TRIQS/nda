// Copyright (c) 2024--present, The Simons Foundation
// This file is part of TRIQS/nda and is licensed under the Apache License, Version 2.0.
// SPDX-License-Identifier: Apache-2.0
// See LICENSE in the root of this distribution for details.

#include <nda/nda.hpp>

enum unscoped_enum { e0, e1 };

// An enum mixed with a valid index must be rejected by the static assertion in the call operator
int main() {
  nda::array<double, 2> a(3, 3);
  return static_cast<int>(a(0, e1));
}
