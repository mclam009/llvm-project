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
// GCC doesn't support the aligned-allocation flags.
// UNSUPPORTED: gcc

// <numeric>

// A translation unit with aligned allocation and one without (-fno-aligned-allocation), linked into one program, both
// reduce an over-aligned type, so both instantiate the OpenMP backend's storage for it, __omp_backend::__buffer, whose
// members differ between the two modes. Each must construct and destroy objects of its own mode, whichever comes first
// in the link, so the mode is a template parameter of __buffer: with one class the linker keeps one constructor and
// one destructor for both, and a constructor of the mode without aligned allocation writes a member past the end of
// an object of the other. Each translation unit constructs a __buffer in storage that a guard follows, checks the
// guard and reduces. -O0 keeps the calls out of line, where the definitions clash.

// RUN: %{cxx} %s %{flags} %{compile_flags} -O0 -c -DTU_ALIGNED -fopenmp -D_LIBCPP_PSTL_BACKEND_OPENMP -o %t.aligned.o
// RUN: %{cxx} %s %{flags} %{compile_flags} -O0 -c -DTU_UNALIGNED -fno-aligned-allocation -fopenmp \
// RUN:   -D_LIBCPP_PSTL_BACKEND_OPENMP -o %t.unaligned.o
// RUN: %{cxx} %s %{flags} %{compile_flags} -O0 -c -DMAIN -o %t.main.o
// RUN: %{cxx} %t.unaligned.o %t.aligned.o %t.main.o %{flags} %{link_flags} -fopenmp -o %t.unaligned_first.exe
// RUN: %{exec} %t.unaligned_first.exe
// RUN: %{cxx} %t.aligned.o %t.unaligned.o %t.main.o %{flags} %{link_flags} -fopenmp -o %t.aligned_first.exe
// RUN: %{exec} %t.aligned_first.exe

#include "test_macros.h"

#if defined(TU_ALIGNED) || defined(TU_UNALIGNED)
#  include <cstddef>
#  include <cstdint>
#  include <execution>
#  include <new>
#  include <numeric>
#  include <vector>

// The same type in both translation units, so that they instantiate the same specializations.
struct alignas(64) Acc {
  long sum;
  explicit Acc(long s) : sum(s) {}
};

struct Plus {
  Acc operator()(const Acc& a, const Acc& b) const { return Acc(a.sum + b.sum); }
  Acc operator()(const Acc& a, long b) const { return Acc(a.sum + b); }
  Acc operator()(long a, const Acc& b) const { return Acc(a + b.sum); }
  Acc operator()(long a, long b) const { return Acc(a + b); }
};

// Internal linkage: each translation unit lays out the storage after its own __buffer.
namespace {
using Buffer = std::__pstl::__omp_backend::__buffer<Acc>;

struct Guarded {
  alignas(Buffer) unsigned char buffer[sizeof(Buffer)];
  volatile long guard;
};

bool check() {
  constexpr long sentinel = 0x5eed;
  Guarded storage;
  storage.guard  = sentinel;
  Buffer* buffer = ::new (static_cast<void*>(storage.buffer)) Buffer(4);
  const bool built =
      static_cast<bool>(*buffer) && reinterpret_cast<std::uintptr_t>(buffer->__get()) % alignof(Acc) == 0;
  buffer->~Buffer();
  if (!built || storage.guard != sentinel)
    return false;
  std::vector<long> v(100000);
  std::iota(v.begin(), v.end(), 0L);
  return std::reduce(std::execution::par, v.begin(), v.end(), Acc(0), Plus()).sum == 99999L * 100000L / 2;
}
} // namespace

#  ifdef TU_ALIGNED
// On a library without aligned allocation, both translation units have the mode without it.
bool aligned_tu_checks() { return check(); }
#  else
static_assert(!_LIBCPP_HAS_ALIGNED_ALLOCATION);
bool unaligned_tu_checks() { return check(); }
#  endif
#endif // TU_ALIGNED || TU_UNALIGNED

#ifdef MAIN
#  include <cassert>

bool aligned_tu_checks();
bool unaligned_tu_checks();

int main(int, char**) {
  assert(aligned_tu_checks());
  assert(unaligned_tu_checks());
  return 0;
}
#endif // MAIN
