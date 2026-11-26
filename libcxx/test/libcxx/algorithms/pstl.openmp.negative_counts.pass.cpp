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
// ADDITIONAL_COMPILE_FLAGS: -fopenmp -D_LIBCPP_PSTL_BACKEND_OPENMP
// ADDITIONAL_COMPILE_FLAGS: -fsanitize=pointer-overflow -fsanitize-trap=pointer-overflow

// <algorithm>

// copy_n, fill_n and generate_n with an execution policy and a count of 0 or less do nothing, and copy_n returns its
// output iterator ([alg.copy], [alg.fill], [alg.generate]: max(0, n) elements), with random-access iterators, null
// pointers (forming first + n there is undefined behaviour, which -fsanitize-trap=pointer-overflow makes a trap) and
// forward iterators, which may not be moved past their range.

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <execution>
#include <iterator>
#include <omp.h>
#include <vector>

#include "test_macros.h"
#include "test_execution_policies.h"

// A forward iterator over an array that checks that it stays in the array.
class BoundedIterator {
public:
  using iterator_category = std::forward_iterator_tag;
  using value_type        = int;
  using difference_type   = std::ptrdiff_t;
  using pointer           = int*;
  using reference         = int&;

  BoundedIterator() = default;
  BoundedIterator(int* p, int* end) : p_(p), end_(end) {}

  reference operator*() const {
    assert(p_ != end_);
    return *p_;
  }
  pointer operator->() const { return &**this; }
  BoundedIterator& operator++() {
    assert(p_ != end_);
    ++p_;
    return *this;
  }
  BoundedIterator operator++(int) {
    BoundedIterator old = *this;
    ++*this;
    return old;
  }
  friend bool operator==(const BoundedIterator& x, const BoundedIterator& y) { return x.p_ == y.p_; }
  friend bool operator!=(const BoundedIterator& x, const BoundedIterator& y) { return x.p_ != y.p_; }

private:
  int* p_   = nullptr;
  int* end_ = nullptr;
};

template <class Policy>
static void test_counts(Policy&& policy) {
  for (long n : {0L, -1L, -3L, -1000L}) {
    { // random-access iterators
      const std::vector<int> in(10, 1);
      std::vector<int> out(10, -5);
      assert(std::copy_n(policy, in.begin(), n, out.begin()) == out.begin());
      std::fill_n(policy, out.begin(), n, 9);
      std::generate_n(policy, out.begin(), n, [] { return 12; });
      assert(out == std::vector<int>(10, -5));
    }
    { // null pointers: an empty vector's data()
      int* const none = nullptr;
      assert(std::copy_n(policy, none, n, none) == none);
      std::fill_n(policy, none, n, 9);
      std::generate_n(policy, none, n, [] { return 12; });
    }
    { // forward iterators
      int in[4]  = {1, 2, 3, 4};
      int out[4] = {-5, -5, -5, -5};
      const BoundedIterator first(in, in + 4), result(out, out + 4);
      assert(std::copy_n(policy, first, n, result) == result);
      std::fill_n(policy, result, n, 9);
      std::generate_n(policy, result, n, [] { return 12; });
      assert(std::count(out, out + 4, -5) == 4);
    }
  }
}

int main(int, char**) {
  for (int threads : {1, 4}) {
    omp_set_num_threads(threads);
    test_execution_policies([](auto&& policy) { test_counts(policy); });
  }
  return 0;
}
