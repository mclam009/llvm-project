//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03, c++11, c++14
// UNSUPPORTED: libcpp-has-no-incomplete-pstl
// REQUIRES: has-fopenmp
// ADDITIONAL_COMPILE_FLAGS: -fopenmp

// <algorithm>

// The OpenMP backend selected after a libc++ header has been included: __configuration/attributes.h has given the
// translation unit the ODR signature of the default backend, which the parallel algorithms on the OpenMP backend must
// not have, so that is an error rather than definitions with the names of other translation units'.

#include <cstddef>

#define _LIBCPP_PSTL_BACKEND_OPENMP
#include <algorithm>

// expected-error@*:* {{define _LIBCPP_PSTL_BACKEND_OPENMP before the first libc++ header, or with -D}}
