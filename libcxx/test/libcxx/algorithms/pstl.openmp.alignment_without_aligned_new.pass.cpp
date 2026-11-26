//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03, c++11, c++14
// UNSUPPORTED: libcpp-has-no-incomplete-pstl
// UNSUPPORTED: sanitizer-new-delete
// REQUIRES: has-fopenmp
// GCC doesn't support the aligned-allocation flags.
// UNSUPPORTED: gcc
// ADDITIONAL_COMPILE_FLAGS: -fopenmp -D_LIBCPP_PSTL_BACKEND_OPENMP -fno-aligned-allocation

// <algorithm>, <numeric>

// Without aligned allocation (-fno-aligned-allocation, or a library without it) the OpenMP backend still aligns the
// buffers in which it constructs objects of a type that is aligned to more than the default operator new gives: the
// accumulators of a reduction and the elements of a sort. Every default allocation here is 16 bytes past a 64-byte
// boundary, so that a buffer that the backend did not align itself is misaligned, and the ranges are static arrays,
// as std::allocator cannot align the program's own storage without aligned allocation either.

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <execution>
#include <new>
#include <numeric>
#include <omp.h>

#include "test_macros.h"

static_assert(!_LIBCPP_HAS_ALIGNED_ALLOCATION, "");

// Allocations of the default alignment, 16 bytes past a 64-byte boundary. The address of the block that malloc gave is
// kept in the word before the one that is returned.
static void* misaligned_allocate(std::size_t size) {
  void* raw = std::malloc(size + 96);
  if (raw == nullptr)
    return nullptr;
  const std::uintptr_t base       = (reinterpret_cast<std::uintptr_t>(raw) + 8 + 63) & ~std::uintptr_t(63);
  void* result                    = reinterpret_cast<void*>(base + 16);
  static_cast<void**>(result)[-1] = raw;
  return result;
}

static void misaligned_free(void* p) noexcept {
  if (p != nullptr)
    std::free(static_cast<void**>(p)[-1]);
}

void* operator new(std::size_t size) {
  if (void* p = misaligned_allocate(size))
    return p;
  TEST_THROW(std::bad_alloc());
}
void* operator new(std::size_t size, const std::nothrow_t&) noexcept { return misaligned_allocate(size); }
void operator delete(void* p) noexcept { misaligned_free(p); }
void operator delete(void* p, std::size_t) noexcept { misaligned_free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { misaligned_free(p); }

static std::atomic<int> misaligned{0};

// The address goes through a volatile variable: the compiler may assume that an object of an over-aligned type, such
// as *this, has its alignment, and fold the test away.
TEST_NOINLINE static void check_alignment(const void* p, std::size_t alignment) {
  volatile std::uintptr_t address = reinterpret_cast<std::uintptr_t>(p);
  if (address % alignment != 0)
    ++misaligned;
}

// An accumulator aligned to 64 bytes that checks where it is constructed.
struct alignas(64) Acc {
  long sum = 0;
  explicit Acc(long s) : sum(s) { check_alignment(this, alignof(Acc)); }
  Acc(const Acc& a) : sum(a.sum) { check_alignment(this, alignof(Acc)); }
  Acc& operator=(const Acc&) = default;
};

struct Plus {
  Acc operator()(const Acc& a, const Acc& b) const { return Acc(a.sum + b.sum); }
  Acc operator()(const Acc& a, long b) const { return Acc(a.sum + b); }
  Acc operator()(long a, const Acc& b) const { return Acc(a + b.sum); }
  Acc operator()(long a, long b) const { return Acc(a + b); }
};

struct alignas(64) Aligned {
  int key;
  int index;
};

static_assert(alignof(Acc) == 64 && alignof(Aligned) == 64, "");

constexpr int N = 20000;
static long values[N];
static Aligned elements[N], expected[N];

int main(int, char**) {
  // The replacement is in effect for the default alignment.
  {
    void* p = ::operator new(10);
    assert(reinterpret_cast<std::uintptr_t>(p) % 64 == 16);
    ::operator delete(p);
  }

  for (int threads : {2, 4}) {
    omp_set_num_threads(threads);
    for (int n : {1000, 4097, N}) {
      std::iota(values, values + n, 0L);
      const long sum = long(n) * (n - 1) / 2;
      misaligned     = 0;
      assert(std::reduce(std::execution::par, values, values + n, Acc(7), Plus()).sum == 7 + sum);
      assert(std::transform_reduce(std::execution::par, values, values + n, Acc(7), Plus(), [](long x) {
               return x;
             }).sum == 7 + sum);
      assert(misaligned == 0);

      unsigned state = 3;
      for (int i = 0; i < n; ++i) {
        state       = state * 1664525u + 1013904223u;
        elements[i] = Aligned{static_cast<int>((state >> 8) % 50), i};
        expected[i] = elements[i];
      }
      std::stable_sort(std::execution::par, elements, elements + n, [](const Aligned& a, const Aligned& b) {
        check_alignment(&a, alignof(Aligned));
        check_alignment(&b, alignof(Aligned));
        return a.key < b.key;
      });
      std::stable_sort(expected, expected + n, [](const Aligned& a, const Aligned& b) { return a.key < b.key; });
      assert(misaligned == 0);
      for (int i = 0; i < n; ++i)
        assert(elements[i].key == expected[i].key && elements[i].index == expected[i].index);
    }
  }
  return 0;
}
