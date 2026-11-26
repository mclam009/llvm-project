//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03, c++11, c++14
// UNSUPPORTED: libcpp-has-no-incomplete-pstl

// <algorithm>

// Selecting the OpenMP backend of the parallel algorithms without compiling with OpenMP is an error that says so,
// not a failure to find the pragmas' effects or the runtime later. It is the only diagnostic, also with a compiler
// that has no <omp.h> without OpenMP (Apple's Clang): the backend does not include it then. Inputs/pstl.openmp has an
// <omp.h> that is an error, first on the include path, so that the test checks this with every compiler.

// ADDITIONAL_COMPILE_FLAGS: -fno-openmp -D_LIBCPP_PSTL_BACKEND_OPENMP
// ADDITIONAL_COMPILE_FLAGS: -I %{libcxx-dir}/test/libcxx/algorithms/Inputs/pstl.openmp

#include <algorithm>

// expected-error@*:* {{OpenMP parallel backend (_LIBCPP_PSTL_BACKEND_OPENMP) requires compiling with -fopenmp}}
