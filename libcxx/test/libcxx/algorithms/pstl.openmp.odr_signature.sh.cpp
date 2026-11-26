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

// ABI tags have no effect in MSVC mode.
// XFAIL: msvc

// <algorithm>

// A translation unit that selects the OpenMP backend and one that does not, linked into one program, instantiate
// std::for_each(std::execution::par, ...) with the same arguments. Each must run on its own backend, whichever comes
// first in the link, so the selection is part of the ABI tag of the functions that libc++ hides from its ABI
// (_LIBCPP_ODR_SIGNATURE). With one tag the linker keeps one of the two definitions, and the calls of the other
// translation unit run on its backend. Each translation unit checks the nesting level of the parallel regions that
// its callable runs in: 1 on the OpenMP backend, 0 on the others. -O0 keeps the calls out of line, where the
// definitions clash.

// RUN: %{cxx} %s %{flags} %{compile_flags} -O0 -c -DTU_OPENMP -fopenmp -D_LIBCPP_PSTL_BACKEND_OPENMP -o %t.openmp.o
// RUN: %{cxx} %s %{flags} %{compile_flags} -O0 -c -DTU_DEFAULT -o %t.default.o
// RUN: %{cxx} %s %{flags} %{compile_flags} -O0 -c -DMAIN -o %t.main.o
// RUN: %{cxx} %t.openmp.o %t.default.o %t.main.o %{flags} %{link_flags} -fopenmp -o %t.openmp_first.exe
// RUN: %{exec} %t.openmp_first.exe
// RUN: %{cxx} %t.default.o %t.openmp.o %t.main.o %{flags} %{link_flags} -fopenmp -o %t.default_first.exe
// RUN: %{exec} %t.default_first.exe

#include "test_macros.h"

// The type of the callable is the same in both translation units, so their calls instantiate the same specialization.
using Body = void (*)(int&);

#ifdef TU_OPENMP
#  include <algorithm>
#  include <execution>
#  include <omp.h>
#  include <vector>

static void record_level(int& x) { x = omp_get_level(); }

// The OpenMP backend runs the pieces of a long range in a parallel region when it can have two threads.
bool openmp_tu_runs_on_openmp() {
  omp_set_num_threads(2);
  std::vector<int> v(100000, -1);
  Body body = record_level;
  std::for_each(std::execution::par, v.data(), v.data() + v.size(), body);
  return std::all_of(v.begin(), v.end(), [](int level) { return level == 1; });
}
#endif // TU_OPENMP

#ifdef TU_DEFAULT
#  include <algorithm>
#  include <execution>
#  include <vector>

// The program links the OpenMP runtime; this translation unit is compiled without -fopenmp.
extern "C" int omp_get_level(void);
extern "C" void omp_set_num_threads(int);

static void record_level(int& x) { x = omp_get_level(); }

// The default backend runs no parallel region; with two threads, the OpenMP backend would run one, as above.
bool default_tu_runs_on_default() {
  omp_set_num_threads(2);
  std::vector<int> v(100000, -1);
  Body body = record_level;
  std::for_each(std::execution::par, v.data(), v.data() + v.size(), body);
  return std::all_of(v.begin(), v.end(), [](int level) { return level == 0; });
}
#endif // TU_DEFAULT

#ifdef MAIN
#  include <cassert>

bool openmp_tu_runs_on_openmp();
bool default_tu_runs_on_default();

int main(int, char**) {
  assert(default_tu_runs_on_default());
  assert(openmp_tu_runs_on_openmp());
  return 0;
}
#endif // MAIN
